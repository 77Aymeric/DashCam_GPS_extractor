"""Load GPS data from CSV files.

Expected schema (header row required)::

    timestamp,speed_kmh          # minimal
    timestamp,speed_mps          # alternative
    timestamp,speed_kmh,lat,lon  # with coordinates

``timestamp`` may be ISO 8601 (``2026-01-18T15:14:20Z``) or Unix seconds
(``1737213260``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_REQUIRED = {"timestamp"}
_SPEED_COLS = {"speed_kmh", "speed_mps"}
_OPTIONAL = {"lat", "lon", "bearing"}


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a GPS CSV file and return a standardised DataFrame.

    Returns columns: ``timestamp``, ``lat``, ``lon``, ``speed_mps``, ``bearing``.
    """
    path = Path(path)
    empty = pd.DataFrame(columns=["timestamp", "lat", "lon", "speed_mps", "bearing"])

    if not path.is_file():
        logger.error("CSV file not found: %s", path)
        return empty

    df = pd.read_csv(path)
    cols = set(df.columns.str.strip().str.lower())
    # Normalise column names
    df.columns = df.columns.str.strip().str.lower()

    # --- Validate ------------------------------------------------------------
    if "timestamp" not in cols:
        raise ValueError(
            f"CSV must contain a 'timestamp' column. Found columns: {list(df.columns)}"
        )

    has_speed = cols & _SPEED_COLS
    if not has_speed:
        raise ValueError(
            f"CSV must contain 'speed_kmh' or 'speed_mps'. Found columns: {list(df.columns)}"
        )

    # --- Parse timestamps ----------------------------------------------------
    sample = str(df["timestamp"].iloc[0]).strip()
    if sample.replace(".", "").replace("-", "").isdigit() and len(sample) >= 9:
        # Unix timestamp
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(float), unit="s", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # --- Speed → m/s ---------------------------------------------------------
    if "speed_mps" in cols:
        df["speed_mps"] = df["speed_mps"].astype(float)
    else:
        df["speed_mps"] = df["speed_kmh"].astype(float) / 3.6

    # --- Optional columns ----------------------------------------------------
    if "lat" not in df.columns:
        df["lat"] = np.nan
    if "lon" not in df.columns:
        df["lon"] = np.nan
    if "bearing" not in df.columns:
        df["bearing"] = np.nan

    df = df[["timestamp", "lat", "lon", "speed_mps", "bearing"]].copy()
    df.sort_values("timestamp", inplace=True)
    df.drop_duplicates(subset="timestamp", keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df
