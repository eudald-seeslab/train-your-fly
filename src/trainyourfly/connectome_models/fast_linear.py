"""A fast, exact equivalent of :class:`FullGraphModel` for the linear regime.

With ``train_neurons = False`` a pass of :class:`Connectome` is a weighted sum
with no activation function, so ``K`` passes followed by the readout are a
linear map of the photoreceptor activations. Two consequences make training
much cheaper without changing its result:

1. Only the edges lying on a path of exactly ``K`` steps from a photoreceptor
   to a decision-making neuron can affect the output or receive a gradient.
   All the others are dropped, separately for each pass.
2. With ``final_layer = "mean"`` the output needs a single number per image.
   Propagating the readout backwards through the graph (the adjoint) gives one
   weight per photoreceptor, shared by all images, so the cost of the graph no
   longer depends on the batch size.

The images do not change during training either, so their photoreceptor
activations can be computed once (:func:`cache_activations`).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn

from trainyourfly.connectome_models.graph_models import Connectome, FullGraphModel
from trainyourfly.connectome_models.graph_models_helpers import image_norm
from trainyourfly.connectome_models.mbon_readout import make_mbon_readout


def active_edges(
    src: np.ndarray,
    dst: np.ndarray,
    num_nodes: int,
    inputs: np.ndarray,
    outputs: np.ndarray,
    num_passes: int,
) -> list[np.ndarray]:
    """Indices of the edges that carry signal from *inputs* to *outputs* at each pass.

    Edge ``e`` is active at pass ``k`` when ``src[e]`` can be reached from an
    input in ``k`` steps and ``dst[e]`` can reach an output in the remaining
    ``num_passes - k - 1``.
    """

    def mask(nodes):
        m = np.zeros(num_nodes, dtype=bool)
        m[nodes] = True
        return m

    forward = [mask(inputs)]
    for _ in range(num_passes):
        forward.append(mask(dst[forward[-1][src]]))

    backward = [mask(outputs)]
    for _ in range(num_passes):
        backward.append(mask(src[backward[-1][dst]]))
    backward.reverse()

    return [
        np.flatnonzero(forward[k][src] & backward[k + 1][dst])
        for k in range(num_passes)
    ]


class FastLinearModel(nn.Module):
    """Drop-in numerical equivalent of :class:`FullGraphModel` when it is linear.

    Built with the same random state, it starts from the same parameters. The
    forward pass takes the activations of the photoreceptors ``[B, n_inputs]``,
    ordered as in ``input_nodes`` (see :func:`cache_activations`), and accepts
    any batch size. Only the gains of the active edges are parameters.

    Parameters
    ----------
    data_processor, config, random_generator
        As in :class:`FullGraphModel`.
    """

    def __init__(self, data_processor, config, random_generator=None):
        super().__init__()
        if config.train_neurons or getattr(config, "activate_neurons", False):
            raise ValueError("FastLinearModel needs a linear connectome (train_neurons = False)")
        if config.neuron_dropout:
            raise ValueError("FastLinearModel does not support neuron_dropout")

        device = config.DEVICE
        graph_builder = data_processor.graph_builder
        matrix = graph_builder.synaptic_matrix
        self.final_layer = config.final_layer
        self.readout_normalization = getattr(config, "readout_normalization", "batch")
        self.train_edges = config.train_edges
        self.edge_activation_func = Connectome.get_edge_activation_func(
            config.synaptic_limit, config.refined_synaptic_data
        )

        # Same random draws, in the same order, as FullGraphModel
        initial_gain = None
        if config.train_edges:
            initial_gain = torch.empty(matrix.nnz, device=device).uniform_(-1, 1)
        self.final_fc = nn.Linear(
            FullGraphModel.compute_final_layer_size(graph_builder, config),
            data_processor.num_classes,
            dtype=config.dtype,
        )
        self.mbon_readout = make_mbon_readout(graph_builder, config)
        self.decision_making_dropout = nn.Dropout(config.decision_dropout)
        self.decision_making_vector = graph_builder.decision_making_vector.cpu()
        readout = torch.nonzero(self.decision_making_vector == 1).squeeze(1)
        chosen = FullGraphModel.select_decision_making_indices(
            graph_builder, config, random_generator
        )
        if chosen is not None:
            readout = readout[chosen.cpu()]
        readout = readout.numpy()

        inputs = data_processor.neuron_mapper._valid_neuron_idx.cpu().numpy()
        src, dst = matrix.row, matrix.col
        layers = active_edges(
            src, dst, matrix.shape[0], inputs, readout, config.NUM_CONNECTOME_PASSES
        )
        used = np.unique(np.concatenate(layers))

        # Node set of each step; positions within it replace the global indices.
        nodes = [np.unique(src[edges]) for edges in layers]
        if config.final_layer == "mean":
            nodes.append(np.sort(readout))
        else:
            nodes.append(readout)
        self.input_nodes = nodes[0]
        self.num_readout = len(readout)
        self.layer_sizes = [len(n) for n in nodes]
        self.num_passes = len(layers)

        for k, edges in enumerate(layers):
            order = np.argsort(nodes[k + 1])
            post = order[np.searchsorted(nodes[k + 1], dst[edges], sorter=order)]
            for name, values in (
                ("edge", np.searchsorted(used, edges)),
                ("src", np.searchsorted(nodes[k], src[edges])),
                ("dst", post),
            ):
                self.register_buffer(
                    f"{name}_{k}", torch.as_tensor(values, device=device), persistent=False
                )

        self._full_edge_weight = torch.as_tensor(matrix.data, dtype=config.dtype)
        self.register_buffer("used_edges", torch.as_tensor(used, device=device))
        self.register_buffer("edge_weight", self._full_edge_weight[used].to(device))
        if config.train_edges:
            self.edge_weight_multiplier = nn.Parameter(initial_gain[self.used_edges].clone())
            self._initial_gain = initial_gain.cpu()

    def _effective_weights(self) -> torch.Tensor:
        if self.train_edges:
            return self.edge_weight * self.edge_activation_func(self.edge_weight_multiplier)
        return self.edge_weight

    def input_weights(self) -> torch.Tensor:
        """Weight of each photoreceptor in the mean activity of the readout neurons."""
        weights = self._effective_weights()
        v = weights.new_full((self.layer_sizes[-1],), 1.0 / self.num_readout)
        for k in reversed(range(self.num_passes)):
            messages = weights[getattr(self, f"edge_{k}")] * v[getattr(self, f"dst_{k}")]
            v = weights.new_zeros(self.layer_sizes[k]).index_add(
                0, getattr(self, f"src_{k}"), messages
            )
        return v

    def propagate(self, x: torch.Tensor) -> torch.Tensor:
        """Activity ``[B, n_readout]`` of the readout neurons after all the passes."""
        weights = self._effective_weights()
        for k in range(self.num_passes):
            messages = x[:, getattr(self, f"src_{k}")] * weights[getattr(self, f"edge_{k}")]
            x = x.new_zeros(x.shape[0], self.layer_sizes[k + 1]).index_add(
                1, getattr(self, f"dst_{k}"), messages
            )
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Activities reach 1e9: half precision, which autocast picks for ``@``, overflows
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.readout_normalization == "image":
                x = image_norm(self.propagate(x))
                if self.final_layer == "mean":
                    x = x.mean(1, keepdim=True)
                elif self.final_layer == "mbon":
                    x = self.mbon_readout(x)
            else:
                if self.final_layer == "mean":
                    x = (x @ self.input_weights()).unsqueeze(1)
                else:
                    x = self.propagate(x)
                    if self.final_layer == "mbon":
                        x = self.mbon_readout(x)
                # FullGraphModel divides by the norm over the whole batch
                x = x / x.norm()
        return self.final_fc(self.decision_making_dropout(x)).squeeze()

    # ------------------------------------------------------------------
    # Exchange of checkpoints with FullGraphModel
    # ------------------------------------------------------------------

    def full_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict for :class:`FullGraphModel`. Inactive edges keep their initial gain."""
        state = {
            "decision_making_vector": self.decision_making_vector,
            "connectome.edge_weight": self._full_edge_weight,
            "final_fc.weight": self.final_fc.weight.detach().cpu(),
            "final_fc.bias": self.final_fc.bias.detach().cpu(),
        }
        if self.train_edges:
            gain = self._initial_gain.clone()
            gain[self.used_edges.cpu()] = self.edge_weight_multiplier.detach().cpu()
            state["connectome.edge_weight_multiplier"] = gain
        if self.mbon_readout is not None and self.mbon_readout.gain is not None:
            state["mbon_readout.gain"] = self.mbon_readout.gain.detach().cpu()
        return state

    def load_full_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Load a checkpoint of a :class:`FullGraphModel` with the same graph."""
        with torch.no_grad():
            self.final_fc.weight.copy_(state["final_fc.weight"])
            self.final_fc.bias.copy_(state["final_fc.bias"])
            if self.mbon_readout is not None and self.mbon_readout.gain is not None:
                self.mbon_readout.gain.copy_(state["mbon_readout.gain"])
            if self.train_edges:
                gain = state["connectome.edge_weight_multiplier"].cpu()
                self._initial_gain = gain.clone()
                self.edge_weight_multiplier.copy_(gain[self.used_edges.cpu()])


@torch.no_grad()
def cache_activations(
    data_processor, paths: Sequence[str], input_nodes: np.ndarray, batch_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Photoreceptor activations ``[len(paths), len(input_nodes)]`` and labels.

    Uses the same image pipeline as ``DataProcessor.process_batch``. Only valid
    with a fixed tessellation (``voronoi_criteria = "R7"``).
    """
    if data_processor.voronoi_indices is None:
        raise ValueError("cache_activations needs a fixed tessellation (voronoi_criteria = 'R7')")
    device = data_processor.device
    nodes = torch.as_tensor(input_nodes, device=device)
    activations, labels = [], []
    for start in range(0, len(paths), batch_size):
        images, batch_labels = data_processor.get_data_from_paths(
            paths[start : start + batch_size]
        )
        activations.append(data_processor.get_activations(images)[nodes].t())
        labels.extend(batch_labels)
    return torch.cat(activations), torch.tensor(labels, device=device)
