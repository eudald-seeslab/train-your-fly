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


def test_checkpoints_move_between_models(data_processor):
    config = make_config()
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
