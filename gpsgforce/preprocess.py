"""Preprocessing pipeline: clean, resample, smooth GPS speed data.

The pipeline is designed to work on the standardised DataFrame produced by
the ``io_*`` modules (columns: ``timestamp``, ``lat``, ``lon``, ``speed_mps``,
``bearing``).
"""

from __future__ import annotations

import enum
import logging
import warnings
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SmoothMethod(str, enum.Enum):
    """Available smoothing methods."""

    NONE = "none"
    MEDIAN = "median"
    SGOLAY = "sgolay"
    EMA = "ema"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    *,
    resample_hz: float = 1.0,
    smooth: SmoothMethod | str = SmoothMethod.MEDIAN,
    window: int = 5,
    max_speed_jump_mps: float = 25.0,
) -> pd.DataFrame:
    """Run the full preprocessing pipeline on a GPS DataFrame.

    Parameters
    ----------
    df : DataFrame
        Must contain at least ``timestamp`` (datetime64[ns, UTC]) and
        ``speed_mps`` (float) columns.
    resample_hz : float
        Target sampling frequency in Hz.
    smooth : SmoothMethod or str
        Smoothing algorithm to apply.
    window : int
        Window size for the smoothing filter.
    max_speed_jump_mps : float
        Maximum plausible speed change between consecutive samples (m/s).
        Points that exceed this are removed as spikes.

    Returns
    -------
    DataFrame
        Cleaned, resampled, smoothed data with additional columns
        ``speed_smooth`` and ``confidence``.
    """
    smooth = SmoothMethod(smooth)
    df = df.copy()

    logger.info(
        "Preprocessing %d points (resample=%g Hz, smooth=%s, window=%d)",
        len(df),
        resample_hz,
        smooth.value,
        window,
    )

    # 1. Ensure sorted by time, drop duplicate timestamps
    df.sort_values("timestamp", inplace=True)
    df.drop_duplicates(subset="timestamp", keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 2. Remove impossible speed spikes
    df = _remove_spikes(df, max_speed_jump_mps)

    # 3. Resample to uniform rate
    df = _resample(df, resample_hz)

    # 4. Smooth speed
    df["speed_smooth"] = _smooth(df["speed_mps"].values, smooth, window)

    # 5. Add confidence column
    df["confidence"] = _compute_confidence(df, smooth)

    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _remove_spikes(df: pd.DataFrame, max_jump: float) -> pd.DataFrame:
    """Drop samples where the speed change exceeds *max_jump* m/s."""
    if len(df) < 2:
        return df

    dv = df["speed_mps"].diff().abs()
    mask = dv.fillna(0) <= max_jump
    mask.iloc[0] = True  # always keep the first point
    removed = (~mask).sum()
    if removed:
        logger.info("Removed %d speed spikes (threshold %.1f m/s)", removed, max_jump)
    return df.loc[mask].reset_index(drop=True)


def _resample(df: pd.DataFrame, hz: float) -> pd.DataFrame:
    """Resample the DataFrame to a uniform *hz* rate via linear interpolation."""
    if len(df) < 2:
        return df

    period = pd.Timedelta(seconds=1.0 / hz)
    t_start = df["timestamp"].iloc[0].ceil(period)
    t_end = df["timestamp"].iloc[-1].floor(period)

    if t_start >= t_end:
        return df

    new_index = pd.date_range(start=t_start, end=t_end, freq=period)

    # Use timestamp as numeric for interpolation
    df = df.set_index("timestamp")

    # Numeric columns to interpolate
    num_cols = ["speed_mps", "lat", "lon", "bearing"]
    existing = [c for c in num_cols if c in df.columns]

    # Reindex and interpolate
    combined = df[existing].reindex(df.index.union(new_index)).sort_index()
    combined = combined.interpolate(method="time")
    result = combined.loc[new_index].copy()

    result.index.name = "timestamp"
    result.reset_index(inplace=True)

    return result


def _smooth(speed: np.ndarray, method: SmoothMethod, window: int) -> np.ndarray:
    """Apply the chosen smoothing method and return the smoothed speed array."""
    if method == SmoothMethod.NONE or len(speed) < window:
        return speed.copy()

    if method == SmoothMethod.MEDIAN:
        s = pd.Series(speed)
        return s.rolling(window, center=True, min_periods=1).median().values

    if method == SmoothMethod.EMA:
        s = pd.Series(speed)
        return s.ewm(span=window, adjust=False).mean().values

    if method == SmoothMethod.SGOLAY:
        try:
            from scipy.signal import savgol_filter

            # window must be odd and >= polyorder + 2
            win = window if window % 2 == 1 else window + 1
            win = max(win, 5)
            polyorder = min(2, win - 2)
            return savgol_filter(speed, window_length=win, polyorder=polyorder)
        except ImportError:
            warnings.warn(
                "scipy not installed — falling back to median smoothing. "
                "Install scipy for Savitzky-Golay: pip install scipy",
                stacklevel=2,
            )
            return _smooth(speed, SmoothMethod.MEDIAN, window)

    return speed.copy()


def _compute_confidence(df: pd.DataFrame, smooth: SmoothMethod) -> np.ndarray:
    """Return a 0-1 confidence score based on sampling regularity and smoothing.

    Higher is better.
    """
    n = len(df)
    if n < 2:
        return np.ones(n)

    dt = df["timestamp"].diff().dt.total_seconds().iloc[1:]
    if len(dt) == 0 or dt.std() == 0:
        regularity = 1.0
    else:
        # Coefficient of variation of Δt — 0 means perfectly regular
        cv = dt.std() / dt.mean() if dt.mean() > 0 else 1.0
        regularity = max(0.0, 1.0 - cv)

    # Smoothing penalty (heavier smoothing → lower raw-signal confidence)
    smooth_penalty = {
        SmoothMethod.NONE: 1.0,
        SmoothMethod.MEDIAN: 0.9,
        SmoothMethod.EMA: 0.85,
        SmoothMethod.SGOLAY: 0.95,
    }.get(smooth, 0.9)

    score = regularity * smooth_penalty
    return np.full(n, np.clip(score, 0.0, 1.0))
