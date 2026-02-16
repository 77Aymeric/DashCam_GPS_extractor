"""Parse GPX files into the standard GPS DataFrame format.

Uses the ``gpxpy`` library for robust GPX 1.0/1.1 handling.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import gpxpy
import gpxpy.gpx
import pandas as pd

logger = logging.getLogger(__name__)

# Earth radius in metres (mean)
_R = 6_371_000.0


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in metres between two points."""
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 2 * _R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def load_gpx(path: str | Path) -> pd.DataFrame:
    """Load a GPX file and return a DataFrame.

    Columns: ``timestamp``, ``lat``, ``lon``, ``speed_mps``, ``bearing``.

    If the GPX track points do not contain a ``<speed>`` element, speed is
    computed from Haversine distances between consecutive points.
    """
    path = Path(path)
    empty = pd.DataFrame(columns=["timestamp", "lat", "lon", "speed_mps", "bearing"])

    if not path.is_file():
        logger.error("GPX file not found: %s", path)
        return empty

    with open(path, "r", encoding="utf-8") as fh:
        gpx = gpxpy.parse(fh)

    rows: list[dict] = []
    for track in gpx.tracks:
        for segment in track.segments:
            for point in segment.points:
                if point.time is None:
                    continue
                rows.append(
                    {
                        "timestamp": point.time,
                        "lat": point.latitude,
                        "lon": point.longitude,
                        "speed_mps": point.speed if point.speed is not None else float("nan"),
                        "bearing": float("nan"),
                    }
                )

    if not rows:
        logger.warning("No track points found in %s", path.name)
        return empty

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Fill missing speed from distance / dt
    if df["speed_mps"].isna().any():
        _fill_speed_from_distance(df)

    return df


def _fill_speed_from_distance(df: pd.DataFrame) -> None:
    """Compute speed from Haversine distance ÷ time delta for NaN entries."""
    for i in range(len(df)):
        if not math.isnan(df.at[i, "speed_mps"]):
            continue
        if i == 0:
            df.at[i, "speed_mps"] = 0.0
            continue
        dt = (df.at[i, "timestamp"] - df.at[i - 1, "timestamp"]).total_seconds()
        if dt <= 0:
            df.at[i, "speed_mps"] = 0.0
            continue
        dist = _haversine(
            df.at[i - 1, "lat"],
            df.at[i - 1, "lon"],
            df.at[i, "lat"],
            df.at[i, "lon"],
        )
        df.at[i, "speed_mps"] = dist / dt
