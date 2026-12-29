"""Data layer tests: schema validation, target flip, fingerprint stability."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditrisk.data import fingerprint, to_frame, validate_schema
from creditrisk.schema import RAW_COLUMNS, TARGET


def _assert_synthetic(df: pd.DataFrame):
    assert getattr(df, "attrs", {}).get("is_synthetic") is True, (
        "test data must be SYNTHETIC (labelled), never the real dataset")


def _raw_like(df: pd.DataFrame) -> pd.DataFrame:
    """Return a raw-UCI-style frame with credit_risk col (1=good,2=bad)."""
    _assert_synthetic(df)
    raw = df.copy()
    raw["credit_risk"] = np.where(raw[TARGET] == 1, 2, 1)  # UCI coding
    return raw[RAW_COLUMNS]


def test_validate_schema_accepts_wellformed(synthetic_df):
    raw = _raw_like(synthetic_df)
    schema = validate_schema(raw, expected_rows=len(raw),
                             expected_bad=int((raw["credit_risk"] == 2).sum()))
    assert schema["rows"] == len(synthetic_df)
    assert schema["cols"] == 21
    assert schema["nulls"] == 0


def test_validate_schema_rejects_missing_column(synthetic_df):
    raw = _raw_like(synthetic_df).drop(columns=["amount"])
    with pytest.raises(ValueError, match="col_count|missing|column"):
        validate_schema(raw, expected_rows=len(raw),
                        expected_bad=int((raw["credit_risk"] == 2).sum()))


def test_validate_schema_rejects_unexpected_column(synthetic_df):
    raw = _raw_like(synthetic_df).copy()
    raw["hack"] = 1
    with pytest.raises(ValueError):
        validate_schema(raw, expected_rows=len(raw),
                        expected_bad=int((raw["credit_risk"] == 2).sum()))


def test_to_frame_flips_target_to_default(synthetic_df):
    df = to_frame(_raw_like(synthetic_df))
    assert TARGET in df.columns
    # UCI: 2=bad -> default 1; 1=good -> default 0
    assert (df[TARGET] == 1).sum() == (synthetic_df[TARGET] == 1).sum()


def test_to_frame_idempotent(synthetic_df):
    a = to_frame(_raw_like(synthetic_df))
    b = to_frame(_raw_like(synthetic_df))
    assert a.equals(b)


def test_fingerprint_is_stable_and_64_hex(synthetic_df):
    sha = fingerprint()
    assert isinstance(sha, str) and len(sha) == 64
    assert all(c in "0123456789abcdef" for c in sha)
    # stable across calls
    assert fingerprint() == sha
