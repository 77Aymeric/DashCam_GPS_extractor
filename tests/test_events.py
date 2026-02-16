"""Tests for events.py — event detection logic."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from gpsgforce.events import detect_events, GForceEvent


def _make_df(g_values: list[float], dt: float = 1.0) -> pd.DataFrame:
    """Build a minimal DataFrame with pre-computed g values."""
    n = len(g_values)
    start = datetime(2026, 1, 18, 15, 0, 0, tzinfo=timezone.utc)
    ts = [start + timedelta(seconds=i * dt) for i in range(n)]
    g_arr = np.array(g_values)
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, utc=True),
            "accel_robust_g": g_arr,
            "accel_g": g_arr,
            "speed_kmh": np.full(n, 50.0),
        }
    )


class TestDetectEvents:
    def test_no_events_below_threshold(self):
        df = _make_df([0.1, 0.1, 0.1, -0.1, -0.1])
        events = detect_events(df, threshold_g=0.25, min_event_seconds=2.0)
        assert len(events) == 0

    def test_braking_event(self):
        # 5 seconds of -0.4 g
        g = [0.0, 0.0] + [-0.4] * 5 + [0.0, 0.0]
        df = _make_df(g)
        events = detect_events(df, threshold_g=0.25, min_event_seconds=2.0)
        assert len(events) == 1
        assert events[0].event_type == "braking"
        assert events[0].peak_g < 0

    def test_accel_event(self):
        g = [0.0, 0.0] + [0.35] * 5 + [0.0, 0.0]
        df = _make_df(g)
        events = detect_events(df, threshold_g=0.25, min_event_seconds=2.0)
        assert len(events) == 1
        assert events[0].event_type == "acceleration"
        assert events[0].peak_g > 0

    def test_too_short_event_ignored(self):
        # Only 1 sample at -0.5 g — below min_event_seconds
        g = [0.0, 0.0, -0.5, 0.0, 0.0]
        df = _make_df(g)
        events = detect_events(df, threshold_g=0.25, min_event_seconds=2.0)
        assert len(events) == 0

    def test_multiple_events_sorted(self):
        # Two events: one at -0.3 g, one at -0.6 g
        g = [0.0] * 3 + [-0.3] * 4 + [0.0] * 5 + [-0.6] * 4 + [0.0] * 3
        df = _make_df(g)
        events = detect_events(df, threshold_g=0.25, min_event_seconds=2.0)
        assert len(events) == 2
        # Sorted by |peak_g| descending
        assert abs(events[0].peak_g) >= abs(events[1].peak_g)

    def test_to_dict_serialisation(self):
        g = [0.0, 0.0] + [-0.4] * 3 + [0.0, 0.0]
        df = _make_df(g)
        events = detect_events(df, threshold_g=0.25, min_event_seconds=2.0)
        if events:
            d = events[0].to_dict()
            assert isinstance(d["start_time"], str)
            assert isinstance(d["peak_g"], float)
