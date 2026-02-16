"""Tests for accel.py — central finite difference and g conversion."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from gpsgforce.accel import compute_acceleration, G, _central_diff


class TestCentralDiff:
    def test_constant_speed_zero_accel(self):
        v = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        a = _central_diff(v, t)
        np.testing.assert_allclose(a, 0.0, atol=1e-10)

    def test_linear_speed_constant_accel(self):
        # v = 2t → a = 2 m/s²
        t = np.arange(0, 10, dtype=float)
        v = 2.0 * t
        a = _central_diff(v, t)
        # All interior points should be exactly 2.0; boundaries approx 2.0
        np.testing.assert_allclose(a, 2.0, atol=1e-10)

    def test_single_point(self):
        a = _central_diff(np.array([5.0]), np.array([0.0]))
        assert len(a) == 1
        assert a[0] == 0.0

    def test_two_points(self):
        a = _central_diff(np.array([0.0, 5.0]), np.array([0.0, 1.0]))
        np.testing.assert_allclose(a, [5.0, 5.0])


class TestComputeAcceleration:
    def _make_df(self, speeds_mps: list[float], dt: float = 1.0) -> pd.DataFrame:
        n = len(speeds_mps)
        start = datetime(2026, 1, 18, 15, 0, 0, tzinfo=timezone.utc)
        ts = [start + timedelta(seconds=i * dt) for i in range(n)]
        return pd.DataFrame(
            {
                "timestamp": pd.to_datetime(ts, utc=True),
                "speed_mps": speeds_mps,
            }
        )

    def test_columns_added(self):
        df = self._make_df([0.0, 5.0, 10.0, 15.0, 20.0])
        result = compute_acceleration(df)
        for col in ("accel_mps2", "accel_g", "speed_kmh"):
            assert col in result.columns

    def test_g_conversion(self):
        # Constant accel of 1 g ≈ 9.80665 m/s²
        # v increases by G each second
        speeds = [i * G for i in range(10)]
        df = self._make_df(speeds)
        result = compute_acceleration(df)
        # Interior points should be ~1.0 g
        g_vals = result["accel_g"].values[1:-1]
        np.testing.assert_allclose(g_vals, 1.0, atol=0.01)

    def test_speed_kmh_conversion(self):
        df = self._make_df([10.0, 10.0, 10.0])
        result = compute_acceleration(df)
        np.testing.assert_allclose(result["speed_kmh"].values, 36.0)
