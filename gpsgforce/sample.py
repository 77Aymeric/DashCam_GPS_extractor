"""Generate synthetic sample GPS data for demonstration and testing."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_data(
    duration_s: int = 600,
    hz: float = 1.0,
    noise_std_mps: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic synthetic GPS speed trace (~10 min drive).

    The scenario includes:
    1. Standing start → moderate acceleration to 50 km/h (0–30 s)
    2. Cruise at ~50 km/h (30–120 s)
    3. Gentle acceleration to 80 km/h (120–160 s)
    4. Cruise at ~80 km/h (160–300 s)
    5. Hard braking to 20 km/h (~0.45 g) (300–310 s)
    6. Re-accelerate to 60 km/h (310–350 s)
    7. Cruise at ~60 km/h (350–480 s)
    8. Moderate braking to stop (~0.3 g) (480–500 s)
    9. Stopped (500–520 s)
    10. Slow acceleration to 40 km/h (520–560 s)
    11. Cruise (560–590 s)
    12. Gentle stop (590–600 s)

    Parameters
    ----------
    duration_s : int
        Total duration in seconds.
    hz : float
        Sampling frequency.
    noise_std_mps : float
        Standard deviation of Gaussian noise added to speed (m/s).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: ``timestamp``, ``lat``, ``lon``, ``speed_mps``, ``bearing``.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * hz)
    t = np.arange(n) / hz  # seconds

    # Build target speed profile (km/h)
    speed_kmh = np.zeros(n)
    for i in range(n):
        s = t[i]
        if s < 30:
            speed_kmh[i] = (s / 30) * 50
        elif s < 120:
            speed_kmh[i] = 50
        elif s < 160:
            speed_kmh[i] = 50 + ((s - 120) / 40) * 30
        elif s < 300:
            speed_kmh[i] = 80
        elif s < 310:
            # Hard braking: 80 → 20 in 10 s ≈ 0.45 g
            speed_kmh[i] = 80 - ((s - 300) / 10) * 60
        elif s < 350:
            speed_kmh[i] = 20 + ((s - 310) / 40) * 40
        elif s < 480:
            speed_kmh[i] = 60
        elif s < 500:
            # Moderate braking: 60 → 0 in 20 s ≈ 0.08 g
            speed_kmh[i] = 60 * (1 - (s - 480) / 20)
        elif s < 520:
            speed_kmh[i] = 0
        elif s < 560:
            speed_kmh[i] = ((s - 520) / 40) * 40
        elif s < 590:
            speed_kmh[i] = 40
        else:
            speed_kmh[i] = max(0, 40 * (1 - (s - 590) / 10))

    speed_mps = speed_kmh / 3.6
    # Add GPS noise
    speed_mps += rng.normal(0, noise_std_mps, n)
    speed_mps = np.clip(speed_mps, 0, None)

    # Generate synthetic lat/lon (straight line heading north from Paris)
    base_lat = 48.8566
    base_lon = 2.3522
    cumulative_dist = np.cumsum(speed_mps / hz)
    lat = base_lat + cumulative_dist / 111_320  # ~111 km per degree latitude
    lon = np.full(n, base_lon)

    # Timestamps
    start = datetime(2026, 1, 18, 15, 14, 20, tzinfo=timezone.utc)
    timestamps = [start + timedelta(seconds=float(ti)) for ti in t]

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "lat": lat,
            "lon": lon,
            "speed_mps": speed_mps,
            "bearing": np.zeros(n),
        }
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def save_sample_csv(out_path: str | Path = "sample_gps.csv", **kwargs) -> Path:
    """Generate sample data and save as CSV."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sample_data(**kwargs)
    # Export with speed_kmh for CSV compatibility
    export = df[["timestamp", "lat", "lon"]].copy()
    export["speed_kmh"] = df["speed_mps"] * 3.6
    export.to_csv(out_path, index=False)
    return out_path
