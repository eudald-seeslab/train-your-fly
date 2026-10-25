from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import coo_matrix
import torch
from torch.nn.functional import leaky_relu

from trainyourfly.connectome_models.graph_builder import GraphBuilder
from trainyourfly.connectome_models.graph_models import Connectome
from trainyourfly.connectome_models.population import PopulationConnectome

NUM_NODES, NUM_EDGES, BATCH = 30, 200, 4


def _builder(signed: bool = False) -> GraphBuilder:
    rng = np.random.default_rng(1714)
    pairs = rng.choice(NUM_NODES * NUM_NODES, size=NUM_EDGES, replace=False)
    pre, post = np.divmod(pairs, NUM_NODES)
    syn = rng.integers(1, 20, size=NUM_EDGES).astype(np.float32)
    if signed:
        syn *= rng.choice([-1.0, 1.0], size=NUM_EDGES).astype(np.float32)
    matrix = coo_matrix((syn, (pre, post)), shape=(NUM_NODES, NUM_NODES))
    return GraphBuilder.from_synaptic_matrix(matrix, device=torch.device("cpu"))


def _config(**overrides) -> SimpleNamespace:
    config = dict(
        NUM_CONNECTOME_PASSES=3,
        batch_size=BATCH,
        train_edges=False,
        train_neurons=False,
        lambda_func=leaky_relu,
        neuron_normalization="min_max",
        refined_synaptic_data=False,
        synaptic_limit=True,
        dtype=torch.float32,
        DEVICE=torch.device("cpu"),
        neuron_dropout=0.0,
    )
    config.update(overrides)
    return SimpleNamespace(**config)


def _through_connectome(model: Connectome, gb: GraphBuilder, x: torch.Tensor) -> torch.Tensor:
    """Run ``x`` (``[num_nodes, B]``) through the PyG model, as training does."""
    data, _ = gb.build_batch(x, [0] * x.shape[1])
    out = model.eval()(data.x, data.edge_index.long())
    return out.view(x.shape[1], -1).t()


@pytest.mark.parametrize(
    "regime",
    [
        dict(),
        dict(train_edges=True),
        dict(train_edges=True, refined_synaptic_data=True),
        dict(train_edges=True, synaptic_limit=False),
        dict(train_neurons=True),
        dict(train_neurons=True, neuron_normalization="log1p"),
        dict(train_edges=True, train_neurons=True),
        dict(activate_neurons=True, neuron_normalization="mean", lambda_func=torch.tanh),
        dict(activate_neurons=True, neuron_normalization="mean", normalization_scale=1.0, lambda_func=torch.tanh,
             refined_synaptic_data=True, train_edges=True),
        dict(train_neurons=True, neuron_normalization="mean", lambda_func=torch.tanh),
    ],
)
def test_population_forward_is_the_connectome_forward(regime):
    torch.manual_seed(7)
    gb = _builder(signed=regime.get("refined_synaptic_data", False))
    config = _config(**regime)
    model = Connectome(SimpleNamespace(graph_builder=gb), config)
    population = PopulationConnectome.from_connectome(model, gb)

    x = torch.rand(NUM_NODES, BATCH)
    expected = _through_connectome(model, gb, x)
    assert torch.allclose(population(x), expected, rtol=1e-4, atol=1e-5)
    assert population.num_passes == 3 and population.num_nodes == NUM_NODES


def test_untrained_population_is_the_synapse_counts():
    gb = _builder()
    config = _config()
    population = PopulationConnectome.from_graph_builder(gb, config)
    model = Connectome(SimpleNamespace(graph_builder=gb), config)

    x = torch.rand(NUM_NODES, BATCH)
    assert torch.allclose(population(x), _through_connectome(model, gb, x), rtol=1e-4)
    # One brain does not depend on who else is in the population.
    assert torch.allclose(population(x[:, :1]), population(x)[:, :1], rtol=1e-5)


def test_gains_scale_outputs_and_inputs_every_pass():
    gb = _builder()
    population = PopulationConnectome.from_graph_builder(gb, _config(NUM_CONNECTOME_PASSES=2))
    W = gb.to_torch_sparse_csr(torch.device("cpu")).to_dense()

    x = torch.rand(NUM_NODES, BATCH)
    pre = torch.rand(NUM_NODES, BATCH) + 0.5
    post = torch.rand(NUM_NODES, BATCH) + 0.5
    one_pass = lambda state: post * (W @ (pre * state))
    assert torch.allclose(population(x, pre_gain=pre, post_gain=post), one_pass(one_pass(x)), rtol=1e-4)
    # Unit gains are no gains.
    ones = torch.ones(NUM_NODES, BATCH)
    assert torch.allclose(population(x, pre_gain=ones, post_gain=ones), population(x))


def test_mean_normalisation_keeps_the_activity_stationary_whatever_the_scale():
    gb = _builder(signed=True)
    config = _config(activate_neurons=True, neuron_normalization="mean", normalization_scale=3.0,
                     lambda_func=torch.tanh, NUM_CONNECTOME_PASSES=6)
    population = PopulationConnectome.from_graph_builder(gb, config)
    x = torch.rand(NUM_NODES, BATCH)
    levels = []
    out = population(x, on_pass=lambda k, state: levels.append(state.abs().mean(dim=0)))
    assert out.abs().max() < 1.0
    # tanh of an input whose mean absolute value is 1/3: the output stays near that, pass after pass
    for level in levels:
        assert torch.all((level > 0.15) & (level < 0.34))
    # the stimulus can be a thousand times stronger, or the weights a thousand times larger
    assert torch.allclose(population(1000.0 * x), out, rtol=1e-4, atol=1e-6)
    W = gb.to_torch_sparse_csr(torch.device("cpu"))
    stronger = PopulationConnectome(
        torch.sparse_csr_tensor(W.crow_indices(), W.col_indices(), 1000.0 * W.values(), W.shape),
        6, lambda_func=torch.tanh, neuron_normalization="mean", normalization_scale=3.0,
    )
    assert torch.allclose(stronger(x), out, rtol=1e-4, atol=1e-6)
    # a brain that receives nothing stays silent instead of dividing by zero
    assert torch.all(population(torch.zeros(NUM_NODES, 2)) == 0)


def test_mean_norm_divides_each_sample_by_its_own_mean():
    from trainyourfly.connectome_models.graph_models_helpers import mean_norm

    x = torch.tensor([[1.0, -3.0, 0.0, 4.0], [10.0, -30.0, 0.0, 40.0]])
    out = mean_norm(x, scale=2.0)
    assert torch.allclose(out[0], out[1])
    assert torch.allclose(out.abs().mean(dim=1), torch.full((2,), 0.5))
    assert torch.equal(torch.sign(out), torch.sign(x))


def test_on_pass_sees_every_step():
    gb = _builder()
    population = PopulationConnectome.from_graph_builder(gb, _config())
    seen = []
    out = population(torch.rand(NUM_NODES, 2), on_pass=lambda k, state: seen.append((k, state.clone())))
    assert [k for k, _ in seen] == [1, 2, 3]
    assert torch.equal(seen[-1][1], out)


def test_population_needs_csr_and_an_activation_for_thresholds():
    gb = _builder()
    W = gb.to_torch_sparse_csr(torch.device("cpu"))
    with pytest.raises(ValueError, match="CSR"):
        PopulationConnectome(W.to_dense(), 3)
    with pytest.raises(ValueError, match="activation"):
        PopulationConnectome(W, 3, threshold=torch.zeros(NUM_NODES))


def _normalised_population(passes: int = 3) -> PopulationConnectome:
    gb = _builder(signed=True)
    config = _config(activate_neurons=True, neuron_normalization="mean", lambda_func=torch.tanh,
                     NUM_CONNECTOME_PASSES=passes)
    return PopulationConnectome.from_graph_builder(gb, config)


def test_without_memory_the_state_is_ignored():
    population = _normalised_population()
    x, state = torch.rand(NUM_NODES, BATCH), torch.rand(NUM_NODES, BATCH)
    assert torch.equal(population(x, state=state, memory=0.0), population(x))
    assert torch.equal(population(x, state=None, memory=1.0), population(x))


def test_memory_mixes_the_state_in_by_mass():
    population = _normalised_population()
    x, state = torch.rand(NUM_NODES, BATCH), torch.randn(NUM_NODES, BATCH) * 50.0
    # The state enters with `memory` times the mass of the stimulus, whatever its own scale.
    mixed = x + state * (0.5 * x.abs().mean() / state.abs().mean(dim=0, keepdim=True))
    assert torch.allclose(population(x, state=state, memory=0.5), population(mixed), rtol=1e-5, atol=1e-6)
    assert torch.allclose(population(x, state=state * 1000.0, memory=0.5), population(mixed), rtol=1e-4, atol=1e-5)
    # Gains apply to the carried state as they do to the stimulus.
    pre, post = torch.rand(NUM_NODES, BATCH) + 0.5, torch.rand(NUM_NODES, BATCH) + 0.5
    assert torch.allclose(population(x, pre_gain=pre, post_gain=post, state=state, memory=0.5),
                          population(mixed, pre_gain=pre, post_gain=post), rtol=1e-5, atol=1e-6)


def test_a_new_brain_starts_from_the_stimulus_alone():
    population = _normalised_population()
    x, state = torch.rand(NUM_NODES, BATCH), torch.randn(NUM_NODES, BATCH)
    state[:, 0] = 0.0
    out = population(x, state=state, memory=1.0)
    assert torch.allclose(out[:, 0], population(x)[:, 0])
    assert not torch.allclose(out[:, 1], population(x)[:, 1])


def test_memory_carries_across_calls_and_fades_without_it():
    population = _normalised_population()
    first, second = torch.rand(NUM_NODES, BATCH), torch.rand(NUM_NODES, BATCH)
    stateless = population(second)
    carried = population(second, state=population(first), memory=1.0)
    assert not torch.allclose(carried, stateless, atol=1e-3)
    # Less memory, less of the past in the present.
    gap = lambda memory: (population(second, state=population(first), memory=memory) - stateless).abs().mean()
    assert gap(0.1) < gap(1.0) < gap(10.0)


def test_memory_matched_after_the_first_pass():
    population = _normalised_population()
    W = population.weight.to_dense()
    x, state = torch.rand(NUM_NODES, BATCH), torch.randn(NUM_NODES, BATCH)
    # The first pass is W x plus W state scaled to `memory` times its mass, brain by brain;
    # a population that starts the passes from that mixture gives the same output.
    fresh, past = W @ x, W @ state
    share = 0.5 * fresh.abs().mean() / past.abs().mean(dim=0, keepdim=True)
    mixed_first_pass = fresh + past * share
    expected = population(torch.linalg.solve(W, mixed_first_pass))  # the x that W maps to that mixture
    got = population(x, state=state, memory=0.5, memory_match="first_pass")
    assert torch.allclose(got, expected, rtol=1e-3, atol=1e-4)
    assert torch.equal(population(x, state=state, memory=0.0, memory_match="first_pass"), population(x))


def _per_neuron_population(passes: int = 2) -> PopulationConnectome:
    gb = _builder(signed=True)
    config = _config(activate_neurons=True, neuron_normalization="per_neuron", lambda_func=torch.tanh,
                     NUM_CONNECTOME_PASSES=passes)
    return PopulationConnectome.from_graph_builder(gb, config)


def test_per_neuron_normalisation_divides_each_neuron_by_its_own_scale():
    population = _per_neuron_population()
    W = population.weight.to_dense()
    x = torch.rand(NUM_NODES, BATCH)
    scale = torch.rand(NUM_NODES, 1) + 0.1
    floor = 0.1 * scale.mean()
    h = x
    for _ in range(2):
        h = torch.tanh((W @ h) / (3.0 * (scale + floor)))
    assert torch.allclose(population(x, neuron_scale=scale), h, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        population(x)


def test_per_neuron_scale_adapts_in_place_and_reports_the_raw_input():
    population = _per_neuron_population(passes=1)
    W = population.weight.to_dense()
    x = torch.rand(NUM_NODES, BATCH)
    scale = torch.ones(NUM_NODES, BATCH)
    seen = []
    out = population(x, neuron_scale=scale, scale_rate=1.0, on_input=lambda k, raw: seen.append(raw.clone()))
    # The raw input of the first pass is W x, and at a rate of 1 the scale becomes it.
    assert torch.allclose(seen[0], W @ x, rtol=1e-4, atol=1e-5)
    assert torch.allclose(scale, (W @ x).abs(), rtol=1e-4, atol=1e-5)
    # The output was computed with the scale before the update.
    expected = torch.tanh((W @ x) / (3.0 * (1.0 + 0.1)))
    assert torch.allclose(out, expected, rtol=1e-4, atol=1e-5)


def test_plastic_edges_are_each_brain_its_own_weights():
    population = _per_neuron_population()
    W = population.weight.to_dense()
    post, pre = torch.nonzero(W, as_tuple=True)
    post, pre = post[:5], pre[:5]
    delta = torch.randn(5, BATCH)
    x = torch.rand(NUM_NODES, BATCH)
    scale = torch.rand(NUM_NODES, 1) + 0.1
    out = population(x, neuron_scale=scale, plastic=(post, pre, delta))
    for b in range(BATCH):
        Wb = W.clone()
        Wb[post, pre] += delta[:, b]
        h = x[:, b:b + 1]
        for _ in range(2):
            h = torch.tanh((Wb @ h) / (3.0 * (scale + 0.1 * scale.mean())))
        assert torch.allclose(out[:, b:b + 1], h, rtol=1e-4, atol=1e-5)


def _spiking_population(passes: int = 3) -> PopulationConnectome:
    gb = _builder(signed=True)
    return PopulationConnectome.from_graph_builder(gb, _config(NUM_CONNECTOME_PASSES=passes))


def test_spike_is_a_threshold_unit_with_reset_driven_at_every_step():
    population = _spiking_population(passes=2)
    W = population.weight.to_dense()
    x = torch.rand(NUM_NODES, BATCH)
    scale = torch.rand(NUM_NODES, 1) + 0.5
    div = scale + 0.1 * scale.mean()
    v0 = torch.rand(NUM_NODES, BATCH)
    s0 = (torch.rand(NUM_NODES, BATCH) > 0.5).float()
    v, s = v0.clone(), s0.clone()
    rate = population.spike(x, v, s, neuron_scale=scale, leak=0.5, threshold=1.0, gain=2.0)
    ev, es, fired_sum = v0.clone(), s0.clone(), torch.zeros(NUM_NODES, BATCH)
    for _ in range(2):
        ev = 0.5 * ev + (2.0 * (W @ es) + x) / div
        es = (ev > 1.0).float()
        ev = ev * (1 - es)
        fired_sum += es
    assert torch.allclose(v, ev, atol=1e-5) and torch.equal(s, es)
    assert torch.allclose(rate, fired_sum / 2)
    assert set(rate.unique().tolist()) <= {0.0, 0.5, 1.0}


def test_spike_goes_on_from_where_it_left_off():
    population = _spiking_population(passes=3)
    six = _spiking_population(passes=6)
    x = torch.rand(NUM_NODES, BATCH) * 2
    scale = torch.ones(NUM_NODES, 1)
    v, s = torch.zeros(NUM_NODES, BATCH), torch.zeros(NUM_NODES, BATCH)
    a = population.spike(x, v, s, neuron_scale=scale)
    b = population.spike(x, v, s, neuron_scale=scale)
    v6, s6 = torch.zeros(NUM_NODES, BATCH), torch.zeros(NUM_NODES, BATCH)
    both = six.spike(x, v6, s6, neuron_scale=scale)
    assert torch.allclose((a + b) / 2, both) and torch.equal(v, v6) and torch.equal(s, s6)
    # A silent brain with no drive stays silent.
    vz, sz = torch.zeros(NUM_NODES, BATCH), torch.zeros(NUM_NODES, BATCH)
    assert torch.all(population.spike(torch.zeros(NUM_NODES, BATCH), vz, sz, neuron_scale=scale) == 0)


def test_noisy_spikes_fire_with_the_sigmoid_of_the_distance_to_threshold():
    population = _spiking_population(passes=1)
    n = 20000
    gb = population  # one step on a brain with no synapses that matter: drive alone
    x = torch.full((NUM_NODES, n), 0.0)
    v = torch.full((NUM_NODES, n), 1.0)
    s = torch.zeros(NUM_NODES, n)
    scale = torch.ones(NUM_NODES, 1)
    rate = gb.spike(x, v, s, neuron_scale=scale, leak=1.0, threshold=1.0, noise=0.5,
                    generator=torch.Generator().manual_seed(0))
    # v stays at 1 (no input), the threshold is 1: they fire half the time
    assert abs(float(rate.mean()) - 0.5) < 0.02


def test_each_neuron_sets_its_own_threshold_to_fire_at_the_target_rate():
    population = _spiking_population(passes=10)
    x = torch.rand(NUM_NODES, BATCH) * 3
    scale = torch.ones(NUM_NODES, 1)
    v, s = torch.zeros(NUM_NODES, BATCH), torch.zeros(NUM_NODES, BATCH)
    theta = torch.ones(NUM_NODES, BATCH)
    for _ in range(300):
        rate = population.spike(x, v, s, neuron_scale=scale, threshold=theta, target_rate=0.1, threshold_rate=0.2)
    driven = x.mean(1) > 0.5
    assert abs(float(rate[driven].mean()) - 0.1) < 0.05
    assert theta.min() >= 0.01


def test_leaky_is_the_euler_rate_equation_with_the_input_at_every_step():
    population = _normalised_population(passes=2)
    W = population.weight.to_dense()
    x = torch.rand(NUM_NODES, BATCH)
    scale = torch.rand(NUM_NODES, 1) + 0.5
    div = 3.0 * (scale + 0.1 * scale.mean())
    h0 = torch.rand(NUM_NODES, BATCH) - 0.5
    h = population.leaky(x, h0.clone(), neuron_scale=scale, alpha=0.3, gain=0.5)
    e = h0
    for _ in range(2):
        e = 0.7 * e + 0.3 * torch.tanh((0.5 * (W @ e) + x) / div)
    assert torch.allclose(h, e, atol=1e-5)
