"""The message passing of :class:`Connectome`, for many brains at once."""

from typing import Callable, Optional

import torch
from torch import nn

from trainyourfly.connectome_models.graph_models import Connectome
from trainyourfly.connectome_models.graph_models_helpers import log_norm, mean_norm, min_max_norm


class PopulationConnectome(nn.Module):
    """Run the connectome for a population of independent brains, inference only.

    :class:`Connectome` batches by repeating the edge list once per sample
    (:meth:`GraphBuilder.build_batch`), which suits the handful of images of a
    training batch and cannot hold hundreds of brains: fifteen million edges
    times the population. Here the state is ``[num_nodes, B]``, one column per
    brain, and a pass is one sparse matmul with ``W[post, pre]``.

    The arithmetic is that of :class:`Connectome`, pass by pass: the same edge
    weights (synapse counts times the squashed gains, when the edges were
    trained), the same normalisation and thresholds (when the neurons were).
    Neurons keep no state between calls unless the caller hands the
    previous output back (``forward(..., state=, memory=)``).
    ``tests/test_population_connectome.py`` checks the two against each other in
    every training regime.

    Parameters
    ----------
    weight : torch.Tensor
        Sparse CSR ``[num_nodes, num_nodes]`` with ``weight[post, pre]`` the
        effective weight of the connection, as
        :meth:`GraphBuilder.to_torch_sparse_csr` returns it for untrained edges.
    num_passes : int
        Number of message-passing steps (``NUM_CONNECTOME_PASSES``).
    lambda_func : callable, optional
        Activation function applied at every pass, after the normalisation
        (``Config.lambda_func``). ``None`` is the regime in which a pass is the
        weighted sum alone (``train_neurons = activate_neurons = False``).
    neuron_normalization, normalization_scale
        Normalisation of the input before the activation, as in ``Config``:
        ``"min_max"``, ``"log1p"`` or ``"mean"``.
    threshold : torch.Tensor, optional
        Per-neuron activation thresholds ``[num_nodes]`` of a model trained
        with ``train_neurons``; ``None`` is thresholds of zero.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        num_passes: int,
        *,
        lambda_func: Optional[Callable] = None,
        neuron_normalization: str = "min_max",
        normalization_scale: float = 3.0,
        threshold: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if weight.layout != torch.sparse_csr:
            raise ValueError("weight must be a sparse CSR tensor, W[post, pre]")
        if threshold is not None and lambda_func is None:
            raise ValueError("thresholds need the activation function they were trained with")
        # 32-bit indices: the matmul reads fewer bytes per edge.
        self.register_buffer(
            "weight",
            torch.sparse_csr_tensor(
                weight.crow_indices().int(),
                weight.col_indices().int(),
                weight.values(),
                weight.shape,
            ),
            persistent=False,
        )
        self.register_buffer("threshold", threshold, persistent=False)
        self.num_passes = num_passes
        self.lambda_func = lambda_func
        self.neuron_normalization = neuron_normalization
        self.normalization_scale = normalization_scale

    @property
    def num_nodes(self) -> int:
        return self.weight.shape[0]

    @classmethod
    def from_graph_builder(cls, graph_builder, config, device=None) -> "PopulationConnectome":
        """The untrained connectome: the synapse counts as they are (the
        classifier-only regime, ``train_edges = train_neurons = False``), with
        the normalisation and activation of ``config`` if it asks for them
        (``activate_neurons``)."""
        device = config.DEVICE if device is None else device
        activate = getattr(config, "activate_neurons", False)
        return cls(
            graph_builder.to_torch_sparse_csr(device, config.dtype),
            config.NUM_CONNECTOME_PASSES,
            lambda_func=config.lambda_func if activate else None,
            neuron_normalization=config.neuron_normalization,
            normalization_scale=getattr(config, "normalization_scale", 3.0),
        )

    @classmethod
    def from_connectome(cls, connectome: Connectome, graph_builder) -> "PopulationConnectome":
        """A trained (or freshly initialised) :class:`Connectome`: its edge
        gains folded into the weights, its thresholds kept."""
        edge_weight = connectome.edge_weight.detach()
        if connectome.train_edges:
            edge_weight = edge_weight * connectome.edge_activation_func(
                connectome.edge_weight_multiplier.detach()
            )
        # ``edge_weight`` follows the COO order of ``synaptic_matrix`` (rows pre, columns post).
        matrix = graph_builder.synaptic_matrix
        post_by_pre = torch.sparse_coo_tensor(
            torch.as_tensor(
                [matrix.col.tolist(), matrix.row.tolist()], device=edge_weight.device
            ),
            edge_weight,
            matrix.shape[::-1],
        ).coalesce().to_sparse_csr()
        threshold = None
        if connectome.train_neurons:
            threshold = connectome.neuron_activation_threshold.detach().abs()
        return cls(
            post_by_pre,
            connectome.num_passes,
            lambda_func=connectome.lambda_func if connectome.activate_neurons else None,
            neuron_normalization=connectome.neuron_normalization,
            normalization_scale=connectome.normalization_scale,
            threshold=threshold,
        )

    @staticmethod
    def remember(x: torch.Tensor, state: torch.Tensor, memory: float) -> torch.Tensor:
        """Where a tick starts when the brain keeps its state: ``x`` plus the previous
        output, the latter scaled so that it enters with ``memory`` times the mass
        of the stimulus.

        The mass of the stimulus is the mean absolute receptor activation over the
        whole population (one number, so a brain in the dark keeps its memory), and
        each brain's state is divided by its own mean absolute value: whatever the
        scales of the receptors and of the activation function, ``memory = 1`` puts
        the present and the past on an equal footing at the door, and the
        normalisation of the first pass then sees only their proportions. A brain
        whose state is all zeros (a new one) starts from ``x`` alone.
        """
        m_x = x.abs().mean()
        m_state = state.abs().mean(dim=0, keepdim=True).clamp_min(1e-30)
        return x + state * (memory * m_x / m_state)

    def synapses(
        self, x: torch.Tensor, plastic: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    ) -> torch.Tensor:
        """``W x``, plus, for ``plastic = (post, pre, delta)``, each brain's own change
        ``delta`` (``[E, B]``) of the weights of the edges ``pre -> post``."""
        y = torch.mm(self.weight, x)
        if plastic is not None:
            post, pre, delta = plastic
            y.index_add_(0, post, delta * x.index_select(0, pre))
        return y

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        pre_gain: Optional[torch.Tensor] = None,
        post_gain: Optional[torch.Tensor] = None,
        on_pass: Optional[Callable[[int, torch.Tensor], None]] = None,
        *,
        state: Optional[torch.Tensor] = None,
        memory: float = 0.0,
        memory_match: str = "input",
        neuron_scale: Optional[torch.Tensor] = None,
        scale_rate: float = 0.0,
        scale_floor: float = 0.1,
        on_input: Optional[Callable[[int, torch.Tensor], None]] = None,
        plastic: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Propagate ``x`` (``[num_nodes, B]``, the receptor activations of ``B``
        brains) through ``num_passes`` passes and return the final state.

        ``pre_gain`` and ``post_gain`` (``[num_nodes, B]``, optional) make the
        brains differ: every pass, a neuron's output is multiplied by its
        ``pre_gain`` and its summed input by its ``post_gain``. ``on_pass(k,
        state)`` is called with the state after each pass ``k`` (from 1), for
        whoever wants to watch the activity spread.

        ``state`` (``[num_nodes, B]``, what this returned for the previous
        stimulus) and ``memory`` keep activity from one call to the next: the
        passes start from :meth:`remember` ``(x, state, memory)`` instead of
        ``x``. Without a state, or with ``memory = 0`` (the default), this is the
        stateless forward pass of :class:`Connectome`, in which the output only
        holds paths of exactly ``num_passes`` synapses from the receptors.

        ``memory_match`` says where the ratio ``memory`` holds. ``"input"``: at the
        door, by the mass of the receptor activations against the state's. ``"first_pass"``:
        after the first pass through the synapses, by the mass of ``W x`` against that
        of ``W state``, each brain its own: what the carried state becomes after one
        pass is far larger than what the receptors become, since the state already
        lies along the modes the synapses amplify, so a small share at the door is a
        large one a pass later; matched there, ``memory`` is the share of the past in
        the mixture where the mixing happens.

        ``neuron_normalization = "per_neuron"`` divides each neuron's summed input by
        ``normalization_scale`` times its own typical input, ``neuron_scale``
        (``[num_nodes, 1]``, one scale for every brain, or ``[num_nodes, B]``, each
        brain its own), plus a floor of ``scale_floor`` times the mean scale so that
        a neuron that hardly ever receives anything is not amplified without bound.
        The gain is then a property of the neuron and not of the brain as a whole:
        a hub with ten thousand synapses and a neuron with ten come out in the same
        range. With ``scale_rate > 0`` the scale is a running mean of the neuron's own
        input, updated in place after every pass (``scale <- scale + rate * (|input| -
        scale)``; ``neuron_scale`` must then be ``[num_nodes, B]``): a neuron that has
        received much lately is divided by more, which is adaptation, and at a rate
        of 1 a refractoriness of one pass. ``on_input(k, input)`` is called with the
        summed input of pass ``k`` before any normalisation, for whoever calibrates
        the scales.

        ``plastic = (post, pre, delta)`` makes some synapses differ between the brains:
        ``post`` and ``pre`` (``[E]``) are the neurons of ``E`` edges and ``delta``
        (``[E, B]``) what each brain adds to the weight of each, so that every pass is
        ``W x`` plus ``delta * x[pre]`` summed onto ``post`` (see :meth:`synapses`).
        """
        if memory_match not in ("input", "first_pass"):
            raise ValueError(f"unknown memory_match {memory_match!r}")
        carrying = state is not None and memory > 0.0
        if carrying and memory_match == "input":
            x = self.remember(x, state, memory)
        for k in range(1, self.num_passes + 1):
            if k == 1 and carrying and memory_match == "first_pass":
                fresh = x if pre_gain is None else x * pre_gain
                past = state if pre_gain is None else state * pre_gain
                fresh, past = self.synapses(fresh, plastic), self.synapses(past, plastic)
                share = memory * fresh.abs().mean() / past.abs().mean(dim=0, keepdim=True).clamp_min(1e-30)
                x = fresh + past * share
            else:
                if pre_gain is not None:
                    x = x * pre_gain
                x = self.synapses(x, plastic)
            if post_gain is not None:
                x = x * post_gain
            if on_input is not None:
                on_input(k, x)
            if self.lambda_func is not None and self.neuron_normalization == "per_neuron":
                if neuron_scale is None:
                    raise ValueError("per_neuron normalisation needs neuron_scale")
                raw = x
                floor = scale_floor * neuron_scale.mean(dim=0, keepdim=True)
                x = x / (self.normalization_scale * (neuron_scale + floor))
                if scale_rate > 0.0:
                    neuron_scale.add_(raw.abs() - neuron_scale, alpha=scale_rate)
                if self.threshold is not None:
                    x = x - self.threshold.view(-1, 1)
                x = self.lambda_func(x)
            elif self.lambda_func is not None:
                # `Connectome.update`, whose samples are rows; here they are columns.
                x = x.t()
                if self.neuron_normalization == "min_max":
                    x = min_max_norm(x)
                elif self.neuron_normalization == "log1p":
                    x = log_norm(x)
                elif self.neuron_normalization == "mean":
                    x = mean_norm(x, self.normalization_scale)
                if self.threshold is not None:
                    x = x - self.threshold
                x = self.lambda_func(x).t()
            if on_pass is not None:
                on_pass(k, x)
        return x

    @torch.no_grad()
    def spike(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        s: torch.Tensor,
        *,
        neuron_scale: torch.Tensor,
        pre_gain: Optional[torch.Tensor] = None,
        post_gain: Optional[torch.Tensor] = None,
        leak: float = 0.5,
        threshold: "float | torch.Tensor" = 1.0,
        gain: float = 1.0,
        target_rate: float = 0.0,
        threshold_rate: float = 0.0,
        threshold_floor: float = 0.01,
        inputs: Optional[torch.Tensor] = None,
        scale_rate: float = 0.0,
        scale_floor: float = 0.1,
        noise: float = 0.0,
        generator: Optional[torch.Generator] = None,
        on_pass: Optional[Callable[[int, torch.Tensor], None]] = None,
        on_input: Optional[Callable[[int, torch.Tensor], None]] = None,
    ) -> torch.Tensor:
        """Neurons that fire or do not, for brains that live in time: ``num_passes``
        steps of a network of threshold units with reset, the receptors driving it at
        every step. Returns each neuron's rate over the steps, ``[num_nodes, B]`` in
        ``[0, 1]``, and updates ``v`` and ``s`` in place, so that the next call goes on
        from where this one left off.

        One step, the same for every neuron: its input is what its presynaptic
        neurons sent at the step before (``s``, 0 or 1, times the signed synapse
        counts, times ``gain``) plus the receptor drive ``x``; the input is divided by
        the neuron's own typical input (``neuron_scale`` plus ``scale_floor`` times
        the mean scale, as in the ``per_neuron`` normalisation of :meth:`forward`) and
        added to its potential ``v``, which keeps ``leak`` of what it held; a neuron
        whose potential exceeds ``threshold`` fires (``s = 1``) and its potential
        goes back to zero. ``pre_gain`` multiplies what a neuron sends and
        ``post_gain`` what it receives, as in :meth:`forward`. With ``scale_rate > 0``
        the scales are running means of each neuron's own |input|, updated in place
        (``neuron_scale`` must then be ``[num_nodes, B]``). With ``noise > 0`` firing is
        stochastic: a neuron fires with probability ``sigmoid((v - threshold) / noise)``
        (drawn with ``generator``), so one near its threshold fires now and then, as
        channel noise makes real neurons do; ``0`` is the hard threshold. ``threshold``
        may be a tensor (``[num_nodes, 1]`` or ``[num_nodes, B]``), one per neuron; with
        ``threshold_rate > 0`` (it must then be ``[num_nodes, B]``) every neuron sets its
        own, in place, so that it fires at ``target_rate`` of the steps. ``inputs``
        (bool ``[num_nodes]``) marks the neurons the stimulus drives directly (receptors,
        and the neurons told an internal state): these are transducers, and fire with
        probability ``1 - exp(-x)`` of their drive at every step, whatever their synapses
        and thresholds say. After each step
        ``threshold *= exp(threshold_rate * (fired - target_rate))``, kept above
        ``threshold_floor`` (intrinsic plasticity). ``on_pass(k, spikes)`` and
        ``on_input(k, input)`` see every step.
        """
        div = neuron_scale + scale_floor * neuron_scale.mean(dim=0, keepdim=True)
        rate = torch.zeros_like(v)
        for k in range(1, self.num_passes + 1):
            out = s if pre_gain is None else s * pre_gain
            current = torch.mm(self.weight, out)
            if post_gain is not None:
                current = current * post_gain
            current = current * gain + x
            if on_input is not None:
                on_input(k, current)
            v.mul_(leak).add_(current / div)
            if noise > 0.0:
                p = torch.sigmoid((v - threshold) / noise)
                fired = (torch.rand(v.shape, generator=generator, device=v.device, dtype=v.dtype) < p).to(v.dtype)
            else:
                fired = (v > threshold).to(v.dtype)
            if inputs is not None:
                p_in = 1.0 - torch.exp(-x.clamp(min=0.0))
                drawn = (torch.rand(v.shape, generator=generator, device=v.device, dtype=v.dtype) < p_in).to(v.dtype)
                fired = torch.where(inputs.view(-1, 1), drawn, fired)
            v.mul_(1.0 - fired)
            s.copy_(fired)
            rate.add_(fired)
            if threshold_rate > 0.0:
                change = torch.exp(threshold_rate * (fired - target_rate))
                if inputs is not None:
                    change = torch.where(inputs.view(-1, 1), torch.ones_like(change), change)
                threshold.mul_(change).clamp_(min=threshold_floor)
            if scale_rate > 0.0:
                neuron_scale.add_(current.abs() - neuron_scale, alpha=scale_rate)
                div = neuron_scale + scale_floor * neuron_scale.mean(dim=0, keepdim=True)
            if on_pass is not None:
                on_pass(k, fired)
        return rate / self.num_passes

    @torch.no_grad()
    def leaky(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        *,
        neuron_scale: torch.Tensor,
        pre_gain: Optional[torch.Tensor] = None,
        post_gain: Optional[torch.Tensor] = None,
        alpha: float = 0.5,
        gain: float = 1.0,
        scale_rate: float = 0.0,
        scale_floor: float = 0.1,
        on_pass: Optional[Callable[[int, torch.Tensor], None]] = None,
        on_input: Optional[Callable[[int, torch.Tensor], None]] = None,
    ) -> torch.Tensor:
        """The rate equation ``tau dh/dt = -h + f(W h + x)`` in ``num_passes`` Euler steps,
        for brains that live in time: at every step each neuron keeps ``1 - alpha`` of
        its activity and moves ``alpha`` of the way to the activation of its input,
        which is what its presynaptic neurons send (times ``gain``) plus the receptor
        drive ``x``, re-injected at every step; the input is divided by
        ``normalization_scale`` times the neuron's own typical input (``neuron_scale``
        plus ``scale_floor`` times the mean scale) before the activation. ``h`` is
        updated in place and returned; the next call goes on from it. ``scale_rate``,
        ``on_pass`` and ``on_input`` are as in :meth:`spike`.
        """
        div = self.normalization_scale * (neuron_scale + scale_floor * neuron_scale.mean(dim=0, keepdim=True))
        for k in range(1, self.num_passes + 1):
            out = h if pre_gain is None else h * pre_gain
            current = torch.mm(self.weight, out)
            if post_gain is not None:
                current = current * post_gain
            current = current * gain + x
            if on_input is not None:
                on_input(k, current)
            h.mul_(1.0 - alpha).add_(self.lambda_func(current / div), alpha=alpha)
            if scale_rate > 0.0:
                neuron_scale.add_(current.abs() - neuron_scale, alpha=scale_rate)
                div = self.normalization_scale * (neuron_scale + scale_floor * neuron_scale.mean(dim=0, keepdim=True))
            if on_pass is not None:
                on_pass(k, h)
        return h
