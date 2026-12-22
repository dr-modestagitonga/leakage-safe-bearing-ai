from dataclasses import replace

import numpy as np
import pytest

from leakage_safe_ai import (
    Dataset,
    envelope_features,
    evaluate,
    neural_network,
    shared_bearings,
    simple_model,
    simulate,
    spectrum_features,
)


@pytest.fixture(scope="module")
def data():
    return simulate(seed=1)


def test_leakage_is_detected():
    assert shared_bearings([1, 1, 2], [2, 3]) == {2}
    assert shared_bearings([1, 1, 2], [3, 4]) == set()


def test_simulated_set_is_balanced_and_repeatable(data):
    assert np.unique(data.bearing).size == 24
    assert np.array_equal(data.windows, simulate(seed=1).windows)
    for b in np.unique(data.bearing):
        assert np.unique(data.fault[data.bearing == b]).size == 1


def test_window_split_flatters_the_neural_network(data):
    x = spectrum_features(data)
    leaky = evaluate(x, data, neural_network, "window").mean()
    fair = evaluate(x, data, neural_network, "bearing").mean()
    assert leaky > fair + 0.1


def test_leaky_split_rewards_labels_with_no_meaning(data):
    # Give each bearing a random label. Nothing real can be learned, so a fair test
    # must fall to chance while a leaky test still looks good.
    names = np.random.default_rng(0).permutation(np.repeat(["healthy", "outer", "inner"], 8))
    fake = replace(data, fault=names[data.bearing])
    x = spectrum_features(fake)
    assert evaluate(x, fake, neural_network, "window").mean() > 0.8
    assert evaluate(x, fake, neural_network, "bearing").mean() < 0.55


def test_physical_features_carry_over_to_new_bearings(data):
    assert evaluate(envelope_features(data), data, simple_model, "bearing").mean() > 0.85


def test_bad_input_is_refused(data):
    with pytest.raises(ValueError):
        evaluate(spectrum_features(data), data, simple_model, "random")
    with pytest.raises(ValueError):
        Dataset(np.zeros((3, 10)), np.zeros(2), np.zeros(3), np.zeros(3), 1.0)
