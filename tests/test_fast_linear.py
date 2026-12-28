from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.sparse import random as sparse_random
from torch import nn

from trainyourfly.connectome_models.fast_linear import FastLinearModel, active_edges
from trainyourfly.connectome_models.graph_builder import GraphBuilder
from trainyourfly.connectome_models.graph_models import FullGraphModel

NUM_NODES = 60
INPUTS = np.arange(8)
READOUT = np.arange(50, 60)
BATCH = 4


@pytest.fixture
def data_processor():
    matrix = sparse_random(
        NUM_NODES,
        NUM_NODES,
        density=0.05,
        random_state=3,
        data_rvs=lambda n: np.random.default_rng(3).integers(1, 20, n),
    ).tocoo()
    builder = GraphBuilder.from_synaptic_matrix(matrix, device=torch.device("cpu"))
    vector = torch.zeros(NUM_NODES, dtype=torch.long)
    vector[READOUT] = 1
    builder.decision_making_vector = vector
    # Half of the neurons are MBONs: some receive connections from the readout neurons
    builder.cell_type_names = ["MBON01", "MBON09", "other"]
    builder.node_cell_type = np.where(np.arange(NUM_NODES) % 2 == 0, 2, np.arange(NUM_NODES) // 2 % 2)
    return SimpleNamespace(
        graph_builder=builder,
        num_classes=2,
        neuron_mapper=SimpleNamespace(_valid_neuron_idx=torch.as_tensor(INPUTS)),
    )


def make_config(**overrides):
    values = dict(
        NUM_CONNECTOME_PASSES=3,
        batch_size=BATCH,
        train_edges=True,
        train_neurons=False,
        lambda_func=nn.Identity(),
        neuron_normalization="min_max",
        refined_synaptic_data=False,
        synaptic_limit=True,
        dtype=torch.float32,
        DEVICE=torch.device("cpu"),
        neuron_dropout=0.0,
        decision_dropout=0.0,
        final_layer="mean",
        num_decision_making_neurons=None,
        mbon_gains="neurons",
        avoidance_mbon_types=["MBON01"],
    )
    return SimpleNamespace(**{**values, **overrides})


def make_models(data_processor, config):
    models = []
    for cls in (FullGraphModel, FastLinearModel):
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(1)
        models.append(cls(data_processor, config, generator))
    return models


def batch(data_processor, fast, seed):
    x = torch.zeros(NUM_NODES, BATCH)
    x[INPUTS] = torch.rand(len(INPUTS), BATCH, generator=torch.Generator().manual_seed(seed))
    graph, labels = data_processor.graph_builder.build_batch(x, [0, 1, 1, 0])
    return graph, x[fast.input_nodes].t(), labels


def test_active_edges_on_a_known_graph():
    # 0 -> 1 -> 2 is the only two-step path; 0 -> 3 is a dead end and 4 -> 2 has no input
    src, dst = np.array([0, 1, 0, 4]), np.array([1, 2, 3, 2])
    layers = active_edges(src, dst, 5, np.array([0]), np.array([2]), 2)
    assert [edges.tolist() for edges in layers] == [[0], [1]]


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"NUM_CONNECTOME_PASSES": 5},
        {"final_layer": "nn"},
        {"final_layer": "nn", "num_decision_making_neurons": 6},
        {"num_decision_making_neurons": 6},
        {"refined_synaptic_data": True},
        {"train_edges": False},
        {"readout_normalization": "image"},
        {"readout_normalization": "image", "final_layer": "nn"},
        {"final_layer": "mbon"},
        {"readout_normalization": "image", "final_layer": "mbon", "mbon_gains": "edges"},
        {"readout_normalization": "image", "final_layer": "mbon", "mbon_gains": "none"},
    ],
)
def test_training_matches_full_model(data_processor, overrides):
    config = make_config(**overrides)
    full, fast = make_models(data_processor, config)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-2) for m in (full, fast)]
    criterion = nn.CrossEntropyLoss()

    for step in range(10):
        graph, x, labels = batch(data_processor, fast, step)
        outputs = [full(graph), fast(x)]
        torch.testing.assert_close(outputs[0], outputs[1], atol=1e-4, rtol=1e-4)
        for optimizer, output in zip(optimizers, outputs):
            optimizer.zero_grad()
            criterion(output, labels).backward()
            optimizer.step()

    if config.train_edges:
        gains = full.connectome.edge_weight_multiplier[fast.used_edges]
        torch.testing.assert_close(gains, fast.edge_weight_multiplier, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("final_layer", ["mean", "nn", "mbon"])
def test_image_normalisation_does_not_look_at_the_batch(data_processor, final_layer):
    config = make_config(readout_normalization="image", final_layer=final_layer)
    _, fast = make_models(data_processor, config)
    _, x, _ = batch(data_processor, fast, 0)
    one_by_one = torch.stack([fast(image[None]) for image in x])
    torch.testing.assert_close(fast(x), one_by_one)


def test_mbon_readout_on_a_known_graph():
    from scipy.sparse import coo_matrix
    from trainyourfly.connectome_models.mbon_readout import MBONReadout

    # Neurons 0 and 1 are read. 2 avoids; 3 and 4 approach; 5 is not an MBON
    row, col, count = [0, 1, 0, 1, 0], [2, 2, 3, 4, 5], [3, 1, 6, 2, 9]
    builder = SimpleNamespace(
        synaptic_matrix=coo_matrix((count, (row, col)), shape=(6, 6)),
        cell_type_names=["KC", "MBON01", "MBON09"], node_cell_type=np.array([0, 0, 1, 2, 2, 0]),
    )
    readout = MBONReadout(builder, np.array([0, 1]), ["MBON01"], "none", dtype=torch.float32, device="cpu")
    # Approach: 6/8 of its synapses from 0 and 2/8 from 1. Avoidance: 3/4 and 1/4
    torch.testing.assert_close(readout.readout_weights(), torch.tensor([6 / 8 - 3 / 4, 2 / 8 - 1 / 4]))
    readout = MBONReadout(builder, np.array([0, 1]), ["MBON01"], "neurons", dtype=torch.float32, device="cpu")
    with torch.no_grad():
        readout.gain.copy_(torch.tensor([-100.0, 100.0, 100.0]))  # avoidance is silenced
    torch.testing.assert_close(readout(torch.tensor([[1.0, 2.0]])), torch.tensor([[6 / 8 + 2 * 2 / 8]]))


@pytest.mark.parametrize("final_layer", ["mean", "mbon"])
def test_checkpoints_move_between_models(data_processor, final_layer):
    config = make_config(final_layer=final_layer)
    full, fast = make_models(data_processor, config)
    torch.manual_seed(9)
    other_full, other_fast = FullGraphModel(data_processor, config), FastLinearModel(
        data_processor, config
    )
    graph, x, _ = batch(data_processor, fast, 0)

    other_full.load_state_dict(fast.full_state_dict())
    torch.testing.assert_close(other_full(graph), fast(x))
    other_fast.load_full_state_dict(full.state_dict())
    torch.testing.assert_close(other_fast(x), full(graph))


@pytest.mark.parametrize("overrides", [{"train_neurons": True}, {"neuron_dropout": 0.1}])
def test_unsupported_regimes_are_refused(data_processor, overrides):
    with pytest.raises(ValueError):
        FastLinearModel(data_processor, make_config(**overrides))


def test_autocast_does_not_overflow_the_activity(data_processor):
    config = make_config()
    _, fast = make_models(data_processor, config)
    # weights whose product over three passes is far beyond the float16 range
    fast.edge_weight *= 1e3
    _, x, _ = batch(data_processor, fast, 0)
    with torch.autocast("cpu", dtype=torch.float16):
        out = fast(x)
    torch.testing.assert_close(out.float(), fast(x), atol=1e-2, rtol=1e-2)
