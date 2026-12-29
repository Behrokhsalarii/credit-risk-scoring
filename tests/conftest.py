"""Shared pytest fixtures.

IMPORTANT: tests use SYNTHETIC data generated with a FIXED SEED so the suite is
deterministic, fast and never depends on the real UCI download. The synthetic
frame mirrors the real German Credit schema exactly (same columns/types) so
schema validation and pipelines exercise the same code paths. It is clearly
labelled SYNTHETIC and must never be shipped as a model artefact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditrisk.config import load_config
from creditrisk.schema import (CATEGORICAL, CONTINUOUS, PROTECTED, RAW_COLUMNS, TARGET)

SYNTHETIC_SEED = 20240115

# Levels matching the UCI German Credit coding.
_LEVELS = {
    "status": ["A11", "A12", "A13", "A14"],
    "credit_history": ["A30", "A31", "A32", "A33", "A34"],
    "purpose": ["A40", "A41", "A42", "A43", "A44", "A45", "A46", "A47", "A48", "A49", "A410"],
    "savings": ["A61", "A62", "A63", "A64", "A65"],
    "employment_duration": ["A71", "A72", "A73", "A74", "A75"],
    "installment_rate": ["A81", "A82", "A83", "A84"],
    "personal_status_sex": ["A91", "A92", "A93", "A94"],
    "other_debtors": ["A101", "A102", "A103"],
    "present_residence": ["A121", "A122", "A123", "A124"],
    "property": ["A121", "A122", "A123", "A124"],
    "other_installment_plans": ["A141", "A142", "A143", "A144"],
    "housing": ["A151", "A152", "A153"],
    "number_credits": ["A161", "A162", "A163", "A164"],
    "job": ["A171", "A172", "A173", "A174"],
    "people_liable": ["A181", "A182"],
    "telephone": ["A191", "A192"],
    "foreign_worker": ["A201", "A202"],
}


def _make_synthetic(n: int = 400, seed: int = SYNTHETIC_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = {c: rng.choice(v, size=n) for c, v in _LEVELS.items()}
    cols["duration"] = rng.integers(6, 72, size=n).astype(float)
    cols["amount"] = rng.integers(250, 20000, size=n).astype(float)
    cols["age"] = rng.integers(19, 76, size=n).astype(float)
    # Label depends on amount/age so the model has signal (AUC > 0.5).
    logit = 0.0004 * cols["amount"] - 0.05 * cols["age"] + 0.8 * (
        cols["status"] == "A14") - 1.5
    p = 1 / (1 + np.exp(-logit))
    default = (rng.random(n) < p).astype(int)
    cols[TARGET] = default
    ordered = [c for c in RAW_COLUMNS if c != "credit_risk"] + [TARGET]
    df = pd.DataFrame(cols)[ordered]
    df.attrs["is_synthetic"] = True
    df.attrs["seed"] = seed
    return df


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return _make_synthetic()


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture()
def small_synthetic(synthetic_df):
    return synthetic_df.head(120).reset_index(drop=True)


def assert_synthetic(df: pd.DataFrame):
    """Guard: a frame used in tests must be flagged SYNTHETIC."""
    assert getattr(df, "attrs", {}).get("is_synthetic") is True, (
        "test data must be SYNTHETIC (labelled), never the real dataset")
