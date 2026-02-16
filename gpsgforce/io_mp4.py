"""Extract GPS data from Viofo / Novatek-based dashcam MP4 files.

The Novatek chipset stores GPS samples (1 Hz) inside MP4 ``"free"`` atoms
whose payload starts with the magic bytes ``GPS `` (0x47505320).

An index of these atoms is kept in a ``"gps "`` sub-atom inside ``"moov"``.
If the index is missing we fall back to a brute-force scan for ``freeGPS ``.

Byte layout is **little-endian** for the GPS payload, big-endian for the
standard MP4 atom headers.

Reference: Sergei Franco — nvtk_mp42gpx.py
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
KNOTS_TO_MPS = 0.514444
GPS_MAGIC = b"GPS "
FREE_ATOM = b"free"
GPS_ATOM = b"gps "
MOOV_ATOM = b"moov"
# Atoms that contain sub-atoms (containers)
CONTAINER_ATOMS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta"}

# Payload offset lookup based on the ``unknown_new`` field at +0x0C
_PAYLOAD_OFFSETS: dict[int, int] = {
    0x03F0: 0x10,   # A129 Plus Duo
    0x2C:   0x10,   # A229 new FW
    0x58:   0x30,   # A229 old FW
}
_DEFAULT_PAYLOAD_OFFSET = 0x30  # A119, A129 Duo, most models

# GPS payload struct (from the determined offset):
#   6 × uint32  (hour, minute, second, year, month, day)
#   4 × char    (active, lat_hemi, lon_hemi, unknown)
#   4 × float32 (latitude, longitude, speed_knots, bearing)
_GPS_STRUCT = struct.Struct("<IIIIIIssssffff")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class GpsPoint:
    """A single parsed GPS sample."""

    timestamp: datetime
    latitude: float
    longitude: float
    speed_mps: float
    bearing: float
    active: bool


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def _fix_coordinate(hemisphere: str, value: float) -> float:
    """Convert DDDmm.mmmm to decimal degrees, negating for S/W."""
    minutes = value % 100.0
    degrees = (value - minutes) / 100.0
    result = degrees + minutes / 60.0
    if hemisphere in ("S", "W"):
        return -result
    return result


# ---------------------------------------------------------------------------
# Low-level MP4 atom iteration
# ---------------------------------------------------------------------------

def _iter_atoms(fh: BinaryIO, start: int, end: int):
    """Yield ``(atom_type, atom_start, atom_size)`` tuples."""
    pos = start
    while pos < end - 8:
        fh.seek(pos)
        header = fh.read(8)
        if len(header) < 8:
            break
        size = struct.unpack(">I", header[:4])[0]
        atype = header[4:8]
        if size < 8:
            break
        yield atype, pos, size
        pos += size


def _find_atom(fh: BinaryIO, target: bytes, start: int, end: int) -> tuple[int, int] | None:
    """Return ``(data_start, data_end)`` for the first atom of *target* type."""
    for atype, astart, asize in _iter_atoms(fh, start, end):
        if atype == target:
            return astart + 8, astart + asize
    return None


# ---------------------------------------------------------------------------
# GPS index inside moov → gps
# ---------------------------------------------------------------------------

def _read_gps_index(fh: BinaryIO, gps_start: int, gps_end: int) -> list[tuple[int, int]]:
    """Parse the offset table inside the ``gps `` atom.

    The first 16 bytes are version + build-date; then pairs of
    ``(offset_be_u32, size_be_u32)`` follow.
    """
    fh.seek(gps_start)
    data = fh.read(gps_end - gps_start)
    if len(data) < 24:
        return []

    entries: list[tuple[int, int]] = []
    pos = 16  # skip header
    while pos + 8 <= len(data):
        offset, size = struct.unpack(">II", data[pos : pos + 8])
        if offset == 0 and size == 0:
            break
        entries.append((offset, size))
        pos += 8
    return entries


# ---------------------------------------------------------------------------
# Parse a single GPS "free" atom
# ---------------------------------------------------------------------------

def _parse_gps_atom(fh: BinaryIO, atom_offset: int, atom_size: int) -> GpsPoint | None:
    """Read and parse the GPS payload from a ``free`` atom."""
    fh.seek(atom_offset)
    data = fh.read(min(atom_size, 4096))
    if len(data) < 12:
        return None

    # Verify magic at +0 of the atom data (which is atom_offset + 8 in file,
    # but we've already skipped the 8-byte header when caller provides offset).
    # Actually the caller gives us the atom_start — we need to check +8 for magic.
    # Let's re-read from atom start.
    fh.seek(atom_offset)
    data = fh.read(min(atom_size, 4096))
    if len(data) < 0x30 + _GPS_STRUCT.size:
        return None

    # Check magic "GPS " at byte 8 of the atom (after size+type header already
    # read by caller — but here we sometimes get the full atom including header).
    magic_offset = 0
    if data[0:4] == GPS_MAGIC:
        magic_offset = 0
    elif len(data) > 8 and data[8:12] == GPS_MAGIC:
        magic_offset = 8
    else:
        # Try finding GPS magic anywhere in first 64 bytes
        idx = data[:64].find(GPS_MAGIC)
        if idx < 0:
            return None
        magic_offset = idx

    # Determine payload offset — the lookup table values are absolute offsets
    # from the beginning of the atom (byte 0 = size field), NOT from the magic.
    # unknown_new is the uint32 immediately after the 4-byte "GPS " magic.
    if len(data) >= magic_offset + 8:
        unknown_new = struct.unpack_from("<I", data, magic_offset + 4)[0]
        payload_off = _PAYLOAD_OFFSETS.get(unknown_new, _DEFAULT_PAYLOAD_OFFSET)
    else:
        payload_off = _DEFAULT_PAYLOAD_OFFSET

    # payload_off is from atom start (including the 8-byte header)
    abs_off = payload_off
    if len(data) < abs_off + _GPS_STRUCT.size:
        return None

    fields = _GPS_STRUCT.unpack_from(data, abs_off)
    hour, minute, second, year_raw, month, day = fields[:6]
    active_b, lat_hemi_b, lon_hemi_b, _ = fields[6:10]
    lat_raw, lon_raw, speed_knots, bearing = fields[10:14]

    # Decode char fields
    active_c = active_b.decode("ascii", errors="replace")
    lat_hemi = lat_hemi_b.decode("ascii", errors="replace")
    lon_hemi = lon_hemi_b.decode("ascii", errors="replace")

    is_active = active_c == "A"

    # Sanity checks
    year = year_raw + 2000
    if not (2000 <= year <= 2099):
        return None
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        return None

    try:
        ts = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except ValueError:
        return None

    latitude = _fix_coordinate(lat_hemi, lat_raw)
    longitude = _fix_coordinate(lon_hemi, lon_raw)
    speed_mps = speed_knots * KNOTS_TO_MPS

    # Reject clearly wrong coordinates
    if not (-90 <= latitude <= 90) or not (-180 <= longitude <= 180):
        return None

    return GpsPoint(
        timestamp=ts,
        latitude=latitude,
        longitude=longitude,
        speed_mps=speed_mps,
        bearing=bearing,
        active=is_active,
    )


# ---------------------------------------------------------------------------
# Brute-force scan (fallback)
# ---------------------------------------------------------------------------

def _bruteforce_scan(fh: BinaryIO, file_size: int) -> list[GpsPoint]:
    """Scan entire file for ``freeGPS `` patterns."""
    CHUNK = 1024 * 1024  # 1 MiB
    SEARCH = b"freeGPS "
    points: list[GpsPoint] = []
    pos = 0
    while pos < file_size:
        fh.seek(pos)
        buf = fh.read(CHUNK + 64)  # overlap for boundary matches
        if not buf:
            break
        idx = 0
        while True:
            idx = buf.find(SEARCH, idx)
            if idx < 0:
                break
            abs_pos = pos + idx - 4  # back up 4 bytes for the size field
            pt = _parse_gps_atom(fh, abs_pos, 4096)
            if pt is not None:
                points.append(pt)
            idx += len(SEARCH)
        pos += CHUNK
    return points


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_gps_from_mp4(path: str | Path) -> pd.DataFrame:
    """Extract GPS track from a Novatek / Viofo dashcam MP4 file.

    Parameters
    ----------
    path : str or Path
        Path to the ``.mp4`` file.

    Returns
    -------
    pd.DataFrame
        Columns: ``timestamp``, ``lat``, ``lon``, ``speed_mps``, ``bearing``.
        Empty DataFrame (with correct columns) if no GPS data found.
    """
    path = Path(path)
    empty = pd.DataFrame(columns=["timestamp", "lat", "lon", "speed_mps", "bearing"])

    if not path.is_file():
        logger.error("File not found: %s", path)
        return empty

    file_size = path.stat().st_size
    points: list[GpsPoint] = []

    with open(path, "rb") as fh:
        # --- Try indexed approach first ---
        moov = _find_atom(fh, MOOV_ATOM, 0, file_size)
        if moov is not None:
            moov_start, moov_end = moov
            gps_idx = _find_atom(fh, GPS_ATOM, moov_start, moov_end)
            if gps_idx is not None:
                entries = _read_gps_index(fh, gps_idx[0], gps_idx[1])
                logger.info("Found GPS index with %d entries in %s", len(entries), path.name)
                for offset, size in entries:
                    pt = _parse_gps_atom(fh, offset, size)
                    if pt is not None and pt.active:
                        points.append(pt)

        # --- Fallback: brute-force scan ---
        if not points:
            logger.info("No indexed GPS data, attempting brute-force scan on %s", path.name)
            points = [p for p in _bruteforce_scan(fh, file_size) if p.active]

    if not points:
        logger.warning("No GPS data found in %s", path.name)
        return empty

    df = pd.DataFrame(
        {
            "timestamp": [p.timestamp for p in points],
            "lat": [p.latitude for p in points],
            "lon": [p.longitude for p in points],
            "speed_mps": [p.speed_mps for p in points],
            "bearing": [p.bearing for p in points],
        }
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_mp4_folder(folder: str | Path) -> pd.DataFrame:
    """Load and merge GPS from all MP4 files in *folder*, sorted by time.

    Only files ending in ``F.MP4`` (front camera) are processed by default.
    """
    folder = Path(folder)
    mp4s = sorted(folder.glob("*F.MP4")) + sorted(folder.glob("*F.mp4"))
    if not mp4s:
        # Try all MP4s
        mp4s = sorted(folder.glob("*.MP4")) + sorted(folder.glob("*.mp4"))

    if not mp4s:
        logger.warning("No MP4 files found in %s", folder)
        return pd.DataFrame(columns=["timestamp", "lat", "lon", "speed_mps", "bearing"])

    frames: list[pd.DataFrame] = []
    for p in mp4s:
        logger.info("Processing %s …", p.name)
        df = extract_gps_from_mp4(p)
        if not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame(columns=["timestamp", "lat", "lon", "speed_mps", "bearing"])

    merged = pd.concat(frames, ignore_index=True)
    merged.sort_values("timestamp", inplace=True)
    merged.drop_duplicates(subset="timestamp", keep="first", inplace=True)
    merged.reset_index(drop=True, inplace=True)
    return merged
