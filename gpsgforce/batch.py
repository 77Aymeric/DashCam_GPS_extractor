"""Batch-process all MP4 files and produce a manifest.json for the dashboard."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from gpsgforce.accel import compute_acceleration
from gpsgforce.events import detect_events
from gpsgforce.gps_map import generate_map_html
from gpsgforce.io_mp4 import extract_gps_from_mp4
from gpsgforce.plots import save_plotly_chart
from gpsgforce.preprocess import preprocess
from gpsgforce.report import export_csv, export_events_json

console = Console()


def batch_process(
    input_folder: Path,
    output_folder: Path,
    *,
    resample_hz: float = 1.0,
    smooth: str = "median",
    window: int = 5,
    event_threshold_g: float = 0.25,
    min_event_seconds: float = 2.0,
    max_speed_jump_mps: float = 25.0,
) -> Path:
    """Process every MP4 in *input_folder* and write results to *output_folder*.

    Returns the path to the generated ``manifest.json``.
    """
    mp4s = sorted(
        p for p in input_folder.rglob("*.MP4")
        if not p.name.startswith("._")
    )
    mp4s += sorted(
        p for p in input_folder.rglob("*.mp4")
        if not p.name.startswith("._") and p not in mp4s
    )

    if not mp4s:
        console.print("[red]Aucun fichier MP4 trouvé.[/red]")
        sys.exit(1)

    output_folder.mkdir(parents=True, exist_ok=True)
    clips_dir = output_folder / "clips"
    clips_dir.mkdir(exist_ok=True)

    manifest: list[dict] = []
    gps_traces: list[dict] = []
    errors: list[dict] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Traitement des clips…", total=len(mp4s))

        for mp4_path in mp4s:
            stem = mp4_path.stem  # e.g. 20260118151420_237702F
            clip_dir = clips_dir / stem
            clip_dir.mkdir(exist_ok=True)

            progress.update(task, description=f"[cyan]{stem}")

            try:
                df_raw = extract_gps_from_mp4(mp4_path)
                if df_raw.empty:
                    errors.append({"file": mp4_path.name, "error": "Pas de données GPS"})
                    progress.advance(task)
                    continue

                df = preprocess(
                    df_raw,
                    resample_hz=resample_hz,
                    smooth=smooth,
                    window=window,
                    max_speed_jump_mps=max_speed_jump_mps,
                )
                df = compute_acceleration(df)
                events = detect_events(
                    df,
                    threshold_g=event_threshold_g,
                    min_event_seconds=min_event_seconds,
                    resample_hz=resample_hz,
                )

                # Save outputs (only interactive HTML + events JSON — no PNG to save space)
                html_path = save_plotly_chart(df, events, clip_dir / "gforce_interactive.html")
                json_path = export_events_json(events, clip_dir / "events.json")

                # Save GPS trace for map
                trace_df = df[(df["lat"].abs() > 0.1) & (df["lon"].abs() > 0.1)] if "lat" in df.columns else df
                if not trace_df.empty and "lat" in trace_df.columns:
                    speed_col = "speed_kmh" if "speed_kmh" in trace_df.columns else None
                    trace_data = {
                        "filename": mp4_path.name,
                        "stem": stem,
                        "date": trace_df["timestamp"].iloc[0].strftime("%Y-%m-%d"),
                        "start_time": trace_df["timestamp"].iloc[0].isoformat(),
                        "end_time": trace_df["timestamp"].iloc[-1].isoformat(),
                        "duration_s": round((trace_df["timestamp"].iloc[-1] - trace_df["timestamp"].iloc[0]).total_seconds(), 1),
                        "points": len(trace_df),
                        "max_speed_kmh": round(float(np.nanmax(trace_df[speed_col].values)), 1) if speed_col else 0.0,
                        "avg_speed_kmh": round(float(np.nanmean(trace_df[speed_col].values)), 1) if speed_col else 0.0,
                        "lats": trace_df["lat"].tolist(),
                        "lons": trace_df["lon"].tolist(),
                        "speeds": [round(s, 1) for s in (trace_df[speed_col].values.tolist() if speed_col else [0.0] * len(trace_df))],
                    }
                    gps_trace_path = clip_dir / "gps_trace.json"
                    gps_trace_path.write_text(json.dumps(trace_data, ensure_ascii=False), encoding="utf-8")
                    gps_traces.append(trace_data)

                # Compute stats
                g_col = "accel_robust_g" if "accel_robust_g" in df.columns else "accel_g"
                g = df[g_col].values
                speed = df["speed_kmh"].values if "speed_kmh" in df.columns else np.array([0.0])
                duration = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds()
                start_ts = df["timestamp"].iloc[0]
                end_ts = df["timestamp"].iloc[-1]

                entry = {
                    "filename": mp4_path.name,
                    "stem": stem,
                    "date": start_ts.strftime("%Y-%m-%d"),
                    "start_time": start_ts.isoformat(),
                    "end_time": end_ts.isoformat(),
                    "duration_s": round(duration, 1),
                    "points": len(df),
                    "max_speed_kmh": round(float(np.nanmax(speed)), 1),
                    "avg_speed_kmh": round(float(np.nanmean(speed)), 1),
                    "max_braking_g": round(float(np.nanmin(g)), 3),
                    "max_accel_g": round(float(np.nanmax(g)), 3),
                    "max_abs_g": round(float(np.nanmax(np.abs(g))), 3),
                    "p95_abs_g": round(float(np.percentile(np.abs(g), 95)), 3),
                    "num_events": len(events),
                    "braking_events": len([e for e in events if e.event_type == "braking"]),
                    "accel_events": len([e for e in events if e.event_type == "acceleration"]),
                    "events": [e.to_dict() for e in events],
                    "plot_path": f"clips/{stem}/gforce_interactive.html",
                }
                manifest.append(entry)

            except Exception as exc:
                errors.append({"file": mp4_path.name, "error": str(exc)})

            progress.advance(task)

    # Write manifest
    manifest_path = output_folder / "manifest.json"
    manifest_data = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "total_files": len(mp4s),
        "processed": len(manifest),
        "errors": len(errors),
        "clips": manifest,
        "error_details": errors,
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate GPS map
    if gps_traces:
        map_path = generate_map_html(
            gps_traces,
            out_path=output_folder / "gps_map.html",
            title="GPS Traces — Tous les trajets",
        )
        console.print(f"[blue]Carte GPS → {map_path}[/blue]")

    console.print(f"\n[green]✓ {len(manifest)}/{len(mp4s)} clips traités[/green]")
    if errors:
        console.print(f"[yellow]⚠ {len(errors)} erreurs[/yellow]")
        for e in errors[:5]:
            console.print(f"  [dim]{e['file']}: {e['error']}[/dim]")
    console.print(f"[blue]Manifest → {manifest_path}[/blue]")

    return manifest_path
