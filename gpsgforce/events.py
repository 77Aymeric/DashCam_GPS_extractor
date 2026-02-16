"""Detect braking and acceleration events from the g-force time series.

An *event* is a contiguous segment where ``|accel_g|`` exceeds a threshold
for at least *min_samples* consecutive time steps.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(slots=True)
class GForceEvent:
    """A detected braking or acceleration event."""

    event_type: Literal["braking", "acceleration"]
    start_time: datetime
    end_time: datetime
    duration_s: float
    peak_g: float
    peak_time: datetime
    speed_start_kmh: float
    speed_end_kmh: float

    def to_dict(self) -> dict:
        """Serialise to a JSON-friendly dict."""
        d = asdict(self)
        for k in ("start_time", "end_time", "peak_time"):
            d[k] = d[k].isoformat()
        return d


def detect_events(
    df: pd.DataFrame,
    *,
    threshold_g: float = 0.25,
    min_event_seconds: float = 2.0,
    resample_hz: float = 1.0,
    use_robust: bool = True,
) -> list[GForceEvent]:
    """Scan *df* for events where ``|g| >= threshold_g``.

    Parameters
    ----------
    df : DataFrame
        Must contain ``timestamp``, ``speed_kmh``, and one of
        ``accel_robust_g`` / ``accel_g``.
    threshold_g : float
        Minimum absolute g to qualify as an event.
    min_event_seconds : float
        Minimum contiguous duration in seconds.
    resample_hz : float
        Sampling rate (used to convert seconds → samples).
    use_robust : bool
        If True, use ``accel_robust_g``; otherwise ``accel_g``.

    Returns
    -------
    list[GForceEvent]
        Events sorted by ``|peak_g|`` descending.
    """
    g_col = "accel_robust_g" if (use_robust and "accel_robust_g" in df.columns) else "accel_g"
    g_vals = df[g_col].values.astype(float)
    n = len(g_vals)
    if n == 0:
        return []

    min_samples = max(1, int(min_event_seconds * resample_hz))
    above = np.abs(g_vals) >= threshold_g

    # Find contiguous runs of True in `above`
    events: list[GForceEvent] = []
    i = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n and above[j]:
            j += 1
        length = j - i
        if length >= min_samples:
            seg = df.iloc[i:j]
            g_seg = g_vals[i:j]

            # Peak (most extreme value, preserving sign)
            abs_max_idx = np.argmax(np.abs(g_seg))
            peak_g = float(g_seg[abs_max_idx])

            # Determine event type from sign of peak
            etype: Literal["braking", "acceleration"] = (
                "braking" if peak_g < 0 else "acceleration"
            )

            t_start = seg["timestamp"].iloc[0]
            t_end = seg["timestamp"].iloc[-1]
            duration = (t_end - t_start).total_seconds()

            events.append(
                GForceEvent(
                    event_type=etype,
                    start_time=t_start.to_pydatetime(),
                    end_time=t_end.to_pydatetime(),
                    duration_s=duration,
                    peak_g=peak_g,
                    peak_time=seg["timestamp"].iloc[abs_max_idx].to_pydatetime(),
                    speed_start_kmh=float(seg["speed_kmh"].iloc[0]),
                    speed_end_kmh=float(seg["speed_kmh"].iloc[-1]),
                )
            )
        i = j

    # Sort by absolute peak g descending
    events.sort(key=lambda e: abs(e.peak_g), reverse=True)
    return events
