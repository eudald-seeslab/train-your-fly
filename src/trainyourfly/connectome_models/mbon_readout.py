"""Readout through the mushroom body output neurons (``final_layer = "mbon"``)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MBONReadout(nn.Module):
    """One number per image: approach minus avoidance, read from the MBONs.

    One more pass, from the readout neurons (the Kenyon cells) to the MBONs, with the
    connections of the synaptic matrix. The input of each MBON is the average activity of
    its Kenyon cells, weighted by their synapses. The answer is the average of the approach
    MBONs minus that of the avoidance ones; inside each group an MBON weighs as many
    synapses as it receives from the Kenyon cells.

    Parameters
    ----------
    graph_builder : GraphBuilder
        With ``synaptic_matrix`` and the annotations ``node_cell_type`` and ``cell_type_names``.
    readout : np.ndarray
        Indices of the readout neurons, in the order of the columns of the activity.
    avoidance_types : Sequence[str]
        Cell types of the MBONs that drive avoidance. The other MBONs drive approach.
    gains : str
        What is trained, always between 0 and 1: ``"edges"``, a gain per connection;
        ``"neurons"``, one per MBON; ``"none"``, nothing.
    """

    def __init__(self, graph_builder, readout, avoidance_types, gains, *, dtype, device):
        super().__init__()
        if gains not in ("edges", "neurons", "none"):
            raise ValueError(f"mbon_gains must be 'edges', 'neurons' or 'none', not {gains!r}")
        matrix = graph_builder.synaptic_matrix
        names = np.asarray(graph_builder.cell_type_names, dtype=str)
        node_type = np.asarray(graph_builder.node_cell_type)
        column = np.full(matrix.shape[0], -1)
        column[readout] = np.arange(len(readout))

        is_mbon = np.char.startswith(names, "MBON")[node_type]
        edges = np.flatnonzero((column[matrix.row] >= 0) & is_mbon[matrix.col] & (matrix.data != 0))
        self.mbons, mbon = np.unique(matrix.col[edges], return_inverse=True)
        synapses = matrix.data[edges].astype(np.float64)
        total = np.bincount(mbon, np.abs(synapses), minlength=len(self.mbons))
        avoids = np.isin(names[node_type[self.mbons]], list(avoidance_types))
        if avoids.all() or not avoids.any():
            raise ValueError("the MBON readout needs MBONs of approach and of avoidance")
        side = np.where(avoids, -total / total[avoids].sum(), total / total[~avoids].sum())

        self.num_readout = len(readout)
        weight = synapses / total[mbon] * side[mbon]
        self.register_buffer("source", torch.as_tensor(column[matrix.row[edges]], device=device), persistent=False)
        self.register_buffer("mbon", torch.as_tensor(mbon, device=device), persistent=False)
        self.register_buffer("weight", torch.as_tensor(weight, dtype=dtype, device=device), persistent=False)
        size = {"edges": len(edges), "neurons": len(self.mbons), "none": 0}[gains]
        self.gains = gains
        # sigmoid(0) = 0.5: all the gains start in the middle
        self.gain = nn.Parameter(torch.zeros(size, dtype=dtype, device=device)) if size else None

    def readout_weights(self) -> torch.Tensor:
        """Weight of each readout neuron in the answer."""
        weight = self.weight
        if self.gains == "edges":
            weight = weight * torch.sigmoid(self.gain)
        elif self.gains == "neurons":
            weight = weight * torch.sigmoid(self.gain)[self.mbon]
        return weight.new_zeros(self.num_readout).index_add(0, self.source, weight)

    def forward(self, activity: torch.Tensor) -> torch.Tensor:
        """``[B, n_readout]`` -> ``[B, 1]``."""
        return (activity @ self.readout_weights()).unsqueeze(1)


def make_mbon_readout(graph_builder, config) -> MBONReadout | None:
    """The MBON readout if ``config`` asks for it."""
    if config.final_layer != "mbon":
        return None
    if config.num_decision_making_neurons is not None:
        raise ValueError("the MBON readout uses all the readout neurons: num_decision_making_neurons must be None")
    vector = graph_builder.decision_making_vector.cpu().numpy()
    return MBONReadout(
        graph_builder, np.flatnonzero(vector == 1), config.avoidance_mbon_types, config.mbon_gains,
        dtype=config.dtype, device=config.DEVICE,
    )
