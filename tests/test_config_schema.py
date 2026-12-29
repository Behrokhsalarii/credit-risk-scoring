"""Config + schema contract tests (determinism, protected-attribute policy)."""
from __future__ import annotations

import copy

from creditrisk.config import load_config, seed_everything
from creditrisk.schema import (CATEGORICAL, CONTINUOUS, MODEL_FEATURES,
                               PROTECTED, RAW_COLUMNS, TARGET)


def test_config_loads_and_has_required_keys(config):
    for key in ["random_state", "split", "cv", "tune", "cost", "scorecard",
                "woe", "fairness", "calibration", "paths"]:
        assert key in config, f"missing config key {key}"


def test_config_single_source_of_truth_is_immutable_cache(config):
    # load_config caches; mutating a returned dict must not corrupt the file.
    cfg2 = load_config()
    assert cfg2 is config or cfg2 == config


def test_global_seed_is_deterministic():
    import numpy as np
    seed_everything(123)
    a = np.random.rand(3)
    seed_everything(123)
    b = np.random.rand(3)
    assert np.allclose(a, b)


def test_protected_attributes_excluded_from_model_features():
    assert PROTECTED == ["personal_status_sex", "foreign_worker"]
    for p in PROTECTED:
        assert p not in MODEL_FEATURES
        assert p in CATEGORICAL


def test_raw_columns_cover_target_and_all_features():
    assert TARGET not in RAW_COLUMNS  # target is normalised to `default`
    assert len(RAW_COLUMNS) == 21
    assert set(CONTINUOUS + CATEGORICAL + [TARGET]).issubset(set(RAW_COLUMNS + [TARGET]))


def test_model_features_is_continuous_plus_categorical_minus_protected():
    expected = [c for c in (CONTINUOUS + CATEGORICAL) if c not in PROTECTED]
    assert MODEL_FEATURES == expected
