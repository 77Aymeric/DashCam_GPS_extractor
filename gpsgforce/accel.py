"""Compute longitudinal acceleration from GPS speed data.

Since we only have speed vs time (no raw accelerometer), we estimate
longitudinal acceleration as  ``a(t) ≈ dv/dt``  using central finite
differences.

All output is in m/s² and converted to *g* (1 g = 9.80665 m/s²).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

G = 9.80665  # m/s²


def compute_acceleration(df: pd.DataFrame) -> pd.DataFrame:
    """Add acceleration columns to *df* (modified in-place and returned).

    Requires columns ``timestamp`` (datetime64), ``speed_mps`` (float), and
    optionally ``speed_smooth`` (float).

    Added columns
    -------------
    accel_mps2 : float
        Raw acceleration from ``speed_mps`` via central differences.
    accel_g : float
        ``accel_mps2 / G``.
    accel_robust_mps2 : float
        Acceleration from ``speed_smooth`` (if present, else same as raw).
    accel_robust_g : float
        ``accel_robust_mps2 / G``.
    speed_kmh : float
        Speed in km/h (convenience column).
    """
    df = df.copy()

    # Time axis in seconds
    t = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds().values.astype(float)
    v = df["speed_mps"].values.astype(float)

    df["accel_mps2"] = _central_diff(v, t)
    df["accel_g"] = df["accel_mps2"] / G

    # Robust variant from smoothed speed
    if "speed_smooth" in df.columns:
        vs = df["speed_smooth"].values.astype(float)
        df["accel_robust_mps2"] = _central_diff(vs, t)
    else:
        df["accel_robust_mps2"] = df["accel_mps2"]
    df["accel_robust_g"] = df["accel_robust_mps2"] / G

    # Convenience
    df["speed_kmh"] = df["speed_mps"] * 3.6

    return df


def _central_diff(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Central finite-difference derivative dv/dt.

    Uses forward/backward differences at the boundaries.
    """
    n = len(v)
    a = np.zeros(n)
    if n < 2:
        return a

    # Interior: central differences
    dt = t[2:] - t[:-2]
    # Avoid division by zero
    dt_safe = np.where(dt == 0, 1.0, dt)
    a[1:-1] = (v[2:] - v[:-2]) / dt_safe

    # Boundaries: forward / backward
    dt0 = t[1] - t[0]
    if dt0 > 0:
        a[0] = (v[1] - v[0]) / dt0

    dtn = t[-1] - t[-2]
    if dtn > 0:
        a[-1] = (v[-1] - v[-2]) / dtn

    return a
