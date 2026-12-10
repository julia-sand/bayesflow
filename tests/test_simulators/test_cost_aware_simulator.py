import numpy as np
import pytest


@pytest.fixture()
def simulator():
    from bayesflow.simulators import CostAwareSimulator

    rng = np.random.default_rng(0)
    return CostAwareSimulator(prior=lambda: rng.uniform(size=2), cost_model=lambda theta: theta[:, 0], gmin=0.2)


def g(theta, k=1.0, gmin=0.2):
    return np.maximum(gmin, (theta[:, 0] + gmin) ** k)


def test_training_weights_use_running_mean_across_batches(simulator):
    rng = np.random.default_rng(1)
    batch_a, batch_b = rng.uniform(size=(5, 2)), rng.uniform(size=(13, 2))

    simulator.compute_weights({"parameters": batch_a, "k": np.ones(5)}, stage="training")
    weights_b = simulator.compute_weights({"parameters": batch_b, "k": np.ones(13)}, stage="training")

    pooled_mean = np.mean(np.concatenate([g(batch_a), g(batch_b)]))
    assert simulator.num_samples_seen[1.0] == 18
    np.testing.assert_allclose(simulator.running_mean_g[1.0], pooled_mean)
    np.testing.assert_allclose(weights_b, g(batch_b) / pooled_mean)


def test_inference_weights_do_not_update_running_mean(simulator):
    rng = np.random.default_rng(2)
    train, test = rng.uniform(size=(8, 2)), rng.uniform(size=(4, 2))

    # no training samples seen yet: normalise by the mean of this call
    np.testing.assert_allclose(simulator.compute_weights({"parameters": test, "k": np.ones(4)}).mean(), 1.0)
    assert simulator.running_mean_g == {}

    simulator.compute_weights({"parameters": train, "k": np.ones(8)}, stage="training")
    weights = simulator.compute_weights({"parameters": test, "k": np.ones(4)}, stage="validation")

    assert simulator.num_samples_seen[1.0] == 8
    np.testing.assert_allclose(weights, g(test) / np.mean(g(train)))


def test_running_mean_is_tracked_per_k(simulator):
    rng = np.random.default_rng(3)
    theta = rng.uniform(size=(10, 2))
    k = np.array([1.0, 2.0] * 5)

    weights = simulator.compute_weights({"parameters": theta, "k": k}, stage="training")

    for k_val in (1.0, 2.0):
        g_k = g(theta[k == k_val], k=k_val)
        np.testing.assert_allclose(simulator.running_mean_g[k_val], np.mean(g_k))
        np.testing.assert_allclose(weights[k == k_val], g_k / np.mean(g_k))

    simulator.reset_running_mean()
    assert simulator.running_mean_g == {} and simulator.num_samples_seen == {}
