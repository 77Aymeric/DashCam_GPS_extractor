"""Terminal summary report (``rich``) and file exports (CSV, JSON)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from gpsgforce.events import GForceEvent

logger = logging.getLogger(__name__)
console = Console()


# ---------------------------------------------------------------------------
# Terminal report
# ---------------------------------------------------------------------------

def print_summary(
    df: pd.DataFrame,
    events: list[GForceEvent],
    *,
    top_n: int = 5,
) -> None:
    """Print a rich-formatted summary to the terminal.

    Parameters
    ----------
    df : DataFrame
        Processed data with ``accel_robust_g``, ``speed_kmh``, etc.
    events : list[GForceEvent]
        Detected events (sorted by ``|peak_g|`` desc).
    top_n : int
        Number of top events to show.
    """
    g_col = "accel_robust_g" if "accel_robust_g" in df.columns else "accel_g"
    g = df[g_col].values

    duration = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds()
    dt_series = df["timestamp"].diff().dt.total_seconds().dropna()
    mean_hz = 1.0 / dt_series.mean() if dt_series.mean() > 0 else 0

    max_brake = float(np.min(g))        # most negative
    max_accel = float(np.max(g))        # most positive
    p95 = float(np.percentile(np.abs(g), 95))
    braking_events = [e for e in events if e.event_type == "braking"]
    accel_events = [e for e in events if e.event_type == "acceleration"]

    console.print()
    console.rule("[bold cyan]GPS G-Force — Résumé[/bold cyan]")
    console.print()

    info_table = Table(show_header=False, box=None, padding=(0, 2))
    info_table.add_column("Metric", style="bold")
    info_table.add_column("Value")
    info_table.add_row("Durée totale", f"{duration:.0f} s ({duration / 60:.1f} min)")
    info_table.add_row("Échantillons", f"{len(df)}")
    info_table.add_row("Fréquence moyenne", f"{mean_hz:.2f} Hz")
    info_table.add_row("Max freinage", f"[red]{max_brake:.3f} g[/red]  ({max_brake * 9.80665:.2f} m/s²)")
    info_table.add_row("Max accélération", f"[green]{max_accel:.3f} g[/green]  ({max_accel * 9.80665:.2f} m/s²)")
    info_table.add_row("95e percentile |g|", f"{p95:.3f} g")
    info_table.add_row("Événements freinage", f"{len(braking_events)}")
    info_table.add_row("Événements accélération", f"{len(accel_events)}")
    console.print(info_table)

    # Top events table
    if events:
        console.print()
        console.rule("[bold]Top événements[/bold]")
        ev_table = Table(title=f"Top {min(top_n, len(events))} événements")
        ev_table.add_column("#", style="dim")
        ev_table.add_column("Type")
        ev_table.add_column("Heure début")
        ev_table.add_column("Durée (s)")
        ev_table.add_column("Peak g", justify="right")
        ev_table.add_column("Vitesse début", justify="right")
        ev_table.add_column("Vitesse fin", justify="right")

        for i, ev in enumerate(events[:top_n], 1):
            color = "red" if ev.event_type == "braking" else "green"
            ev_table.add_row(
                str(i),
                f"[{color}]{ev.event_type}[/{color}]",
                ev.start_time.strftime("%H:%M:%S"),
                f"{ev.duration_s:.1f}",
                f"[{color}]{ev.peak_g:.3f}[/{color}]",
                f"{ev.speed_start_kmh:.1f} km/h",
                f"{ev.speed_end_kmh:.1f} km/h",
            )
        console.print(ev_table)

    console.print()


# ---------------------------------------------------------------------------
# File exports
# ---------------------------------------------------------------------------

def export_csv(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Save the processed data as CSV.

    Exported columns: ``timestamp``, ``speed_mps``, ``speed_kmh``,
    ``accel_mps2``, ``accel_g``, ``accel_robust_g``, ``confidence``.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cols = [
        "timestamp",
        "speed_mps",
        "speed_kmh",
        "accel_mps2",
        "accel_g",
        "accel_robust_mps2",
        "accel_robust_g",
        "confidence",
    ]
    existing = [c for c in cols if c in df.columns]
    df[existing].to_csv(out_path, index=False)
    logger.info("CSV exported to %s", out_path)
    return out_path


def export_events_json(events: list[GForceEvent], out_path: str | Path) -> Path:
    """Save detected events as a JSON array."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = [e.to_dict() for e in events]
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Events JSON exported to %s (%d events)", out_path, len(events))
    return out_path
