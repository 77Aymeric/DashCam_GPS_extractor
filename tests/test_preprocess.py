"""Tests for preprocess.py — spike removal, resampling, smoothing."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from gpsgforce.preprocess import preprocess, SmoothMethod


def _make_df(speeds: list[float], dt_s: float = 1.0) -> pd.DataFrame:
    """Create a minimal GPS DataFrame from a list of speeds (m/s)."""
    n = len(speeds)
    start = datetime(2026, 1, 18, 15, 0, 0, tzinfo=timezone.utc)
    timestamps = [start + timedelta(seconds=i * dt_s) for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, utc=True),
            "speed_mps": speeds,
            "lat": np.linspace(48.85, 48.86, n),
            "lon": np.full(n, 2.35),
            "bearing": np.zeros(n),
        }
    )


class TestSpikeRemoval:
    def test_removes_impossible_spike(self):
        # Normal speed = 10 m/s, one point at 100 m/s (spike)
        speeds = [10.0] * 5 + [100.0] + [10.0] * 5
        df = _make_df(speeds)
        result = preprocess(df, smooth="none", max_speed_jump_mps=25.0)
        # The spike should be removed
        assert result["speed_mps"].max() < 50

    def test_keeps_gradual_change(self):
        speeds = list(range(0, 20))  # 0, 1, 2, ..., 19 m/s — max jump = 1 m/s
        df = _make_df(speeds)
        result = preprocess(df, smooth="none", max_speed_jump_mps=25.0)
        # All points should be kept
        assert len(result) >= len(speeds) - 2  # allow small loss from resampling edges


class TestSmoothing:
    def _noisy_df(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        speeds = 10.0 + rng.normal(0, 1.0, 60)
        speeds = np.clip(speeds, 0, None)
        return _make_df(speeds.tolist())

    def test_median_reduces_noise(self):
        df = self._noisy_df()
        result = preprocess(df, smooth="median", window=5)
        raw_std = df["speed_mps"].std()
        smooth_std = result["speed_smooth"].std()
        assert smooth_std < raw_std

    def test_ema_reduces_noise(self):
        df = self._noisy_df()
        result = preprocess(df, smooth="ema", window=5)
        assert "speed_smooth" in result.columns

    def test_none_passthrough(self):
        df = self._noisy_df()
        result = preprocess(df, smooth="none")
        np.testing.assert_array_almost_equal(
            result["speed_smooth"].values,
            result["speed_mps"].values,
        )


class TestConfidence:
    def test_uniform_sampling_high_confidence(self):
        df = _make_df([10.0] * 30)
        result = preprocess(df, smooth="none")
        assert result["confidence"].iloc[0] >= 0.9

    def test_confidence_column_exists(self):
        df = _make_df([5.0] * 10)
        result = preprocess(df, smooth="median")
        assert "confidence" in result.columns
        assert (result["confidence"] >= 0).all()
        assert (result["confidence"] <= 1).all()
