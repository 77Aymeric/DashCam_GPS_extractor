"""Tests for io_mp4.py — Novatek GPS binary parsing."""

from __future__ import annotations

import struct
from datetime import datetime, timezone

import pytest

from gpsgforce.io_mp4 import _fix_coordinate, _parse_gps_atom, GpsPoint


class TestFixCoordinate:
    """Test DDDmm.mmmm → decimal degrees conversion."""

    def test_north_east(self):
        # 48°51.396' N = DDDmm.mmmm → 4851.396
        result = _fix_coordinate("N", 4851.396)
        assert abs(result - 48.8566) < 0.001

    def test_south(self):
        result = _fix_coordinate("S", 3352.200)
        assert result < 0
        expected = -(33 + 52.2 / 60)
        assert abs(result - expected) < 0.001

    def test_west(self):
        result = _fix_coordinate("W", 11823.400)
        assert result < 0
        expected = -(118 + 23.4 / 60)
        assert abs(result - expected) < 0.001

    def test_zero(self):
        assert _fix_coordinate("N", 0.0) == 0.0


class TestParseGpsAtom:
    """Test parsing a synthetic GPS 'free' atom."""

    def _build_atom(
        self,
        *,
        hour: int = 15,
        minute: int = 14,
        second: int = 20,
        year: int = 26,
        month: int = 1,
        day: int = 18,
        active: bytes = b"A",
        lat_hemi: bytes = b"N",
        lon_hemi: bytes = b"E",
        lat: float = 4851.396,
        lon: float = 211.320,
        speed_knots: float = 30.0,
        bearing: float = 90.0,
    ) -> bytes:
        """Build a minimal 'free' atom with GPS payload at default offset 0x30.

        Atom layout (byte offsets from atom start):
          0x00: size (4B BE)
          0x04: "free" (4B)
          0x08: "GPS " magic (4B)
          0x0C: unknown_new (4B LE) — 0 → default payload offset
          0x10: padding (32 bytes)
          0x30: GPS struct (44 bytes) — payload_off = 0x30 from atom start
        """
        magic = b"GPS "
        unknown_new = struct.pack("<I", 0x00000000)  # triggers default offset 0x30
        # Pad from byte 16 (after header + magic + unknown) to byte 0x30 = 48
        padding_to_payload = b"\x00" * (0x30 - 16)

        gps_payload = struct.pack(
            "<IIIIIIssssffff",
            hour, minute, second, year, month, day,
            active, lat_hemi, lon_hemi, b"0",
            lat, lon, speed_knots, bearing,
        )

        atom_data = magic + unknown_new + padding_to_payload + gps_payload
        # Pad to 4096
        atom_data = atom_data.ljust(4096 - 8, b"\x00")
        atom_size = len(atom_data) + 8
        atom = struct.pack(">I", atom_size) + b"free" + atom_data
        return atom

    def test_valid_atom(self, tmp_path):
        atom = self._build_atom()
        fpath = tmp_path / "test.bin"
        fpath.write_bytes(atom)

        with open(fpath, "rb") as fh:
            pt = _parse_gps_atom(fh, 0, len(atom))

        assert pt is not None
        assert pt.active is True
        assert pt.timestamp == datetime(2026, 1, 18, 15, 14, 20, tzinfo=timezone.utc)
        assert abs(pt.latitude - 48.8566) < 0.001
        assert abs(pt.speed_mps - 30.0 * 0.514444) < 0.01
        assert abs(pt.bearing - 90.0) < 0.01

    def test_inactive_point(self, tmp_path):
        atom = self._build_atom(active=b"V")
        fpath = tmp_path / "test.bin"
        fpath.write_bytes(atom)

        with open(fpath, "rb") as fh:
            pt = _parse_gps_atom(fh, 0, len(atom))

        # Point should parse but be marked inactive
        assert pt is not None
        assert pt.active is False

    def test_bad_date_rejected(self, tmp_path):
        atom = self._build_atom(month=13)
        fpath = tmp_path / "test.bin"
        fpath.write_bytes(atom)

        with open(fpath, "rb") as fh:
            pt = _parse_gps_atom(fh, 0, len(atom))

        assert pt is None
