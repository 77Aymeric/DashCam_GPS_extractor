"""CLI entrypoint for GPS G-Force Analyzer.

Usage::

    gpsgforce analyze <file_or_folder> [OPTIONS]
    gpsgforce demo                        # run analysis on synthetic data
    gpsgforce serve [--port 8000]         # start the web UI
"""

from __future__ import annotations

import logging
import sys
from enum import Enum
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler

from gpsgforce.preprocess import SmoothMethod

app = typer.Typer(
    name="gpsgforce",
    help="Approximate vehicle longitudinal G-force from dashcam GPS data.",
    add_completion=False,
)
console = Console()


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )


# ---------------------------------------------------------------------------
# Shared loader
# ---------------------------------------------------------------------------

def _load_data(path: Path, fmt: str) -> "pd.DataFrame":
    """Detect format and load GPS data from *path*."""
    import pandas as pd

    from gpsgforce.io_csv import load_csv
    from gpsgforce.io_gpx import load_gpx
    from gpsgforce.io_mp4 import extract_gps_from_mp4, load_mp4_folder

    if fmt == "auto":
        if path.is_dir():
            fmt = "mp4"
        else:
            ext = path.suffix.lower()
            fmt = {".mp4": "mp4", ".mov": "mp4", ".gpx": "gpx", ".csv": "csv"}.get(ext, "")
            if not fmt:
                console.print(f"[red]Cannot detect format for {path.suffix}. Use --format.[/red]")
                raise typer.Exit(1)

    if fmt == "mp4":
        if path.is_dir():
            return load_mp4_folder(path)
        return extract_gps_from_mp4(path)
    elif fmt == "gpx":
        return load_gpx(path)
    elif fmt == "csv":
        return load_csv(path)
    else:
        console.print(f"[red]Unknown format: {fmt}[/red]")
        raise typer.Exit(1)


def _run_pipeline(
    df: "pd.DataFrame",
    *,
    resample_hz: float,
    smooth: str,
    window: int,
    max_speed_jump_mps: float,
    event_threshold_g: float,
    min_event_seconds: float,
    out: Path,
    plot: bool,
    interactive: bool,
    export_json: bool,
) -> None:
    """Run preprocessing → acceleration → events → outputs."""
    import pandas as pd

    from gpsgforce.accel import compute_acceleration
    from gpsgforce.events import detect_events
    from gpsgforce.plots import save_matplotlib_plot, save_plotly_chart
    from gpsgforce.report import export_csv, export_events_json, print_summary

    if df.empty:
        console.print("[red]Aucune donnée GPS trouvée.[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Données chargées : {len(df)} points GPS[/cyan]")

    # Preprocess
    from gpsgforce.preprocess import preprocess

    df = preprocess(
        df,
        resample_hz=resample_hz,
        smooth=smooth,
        window=window,
        max_speed_jump_mps=max_speed_jump_mps,
    )
    console.print(f"[cyan]Après prétraitement : {len(df)} points[/cyan]")

    # Acceleration
    df = compute_acceleration(df)

    # Events
    events = detect_events(
        df,
        threshold_g=event_threshold_g,
        min_event_seconds=min_event_seconds,
        resample_hz=resample_hz,
    )

    # Summary
    print_summary(df, events)

    # Exports
    out.mkdir(parents=True, exist_ok=True)
    export_csv(df, out / "gforce_data.csv")
    console.print(f"[green]CSV → {out / 'gforce_data.csv'}[/green]")

    if export_json:
        export_events_json(events, out / "events.json")
        console.print(f"[green]JSON → {out / 'events.json'}[/green]")

    if plot:
        save_matplotlib_plot(df, events, out / "gforce_plot.png")
        console.print(f"[green]Plot PNG → {out / 'gforce_plot.png'}[/green]")

    if interactive:
        save_plotly_chart(df, events, out / "gforce_interactive.html")
        console.print(f"[green]Plot HTML → {out / 'gforce_interactive.html'}[/green]")

    console.print("\n[bold green]✓ Analyse terminée ![/bold green]")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@app.command()
def analyze(
    path: Path = typer.Argument(..., help="Fichier (MP4/GPX/CSV) ou dossier de fichiers MP4."),
    out: Path = typer.Option(Path("./out"), "--out", "-o", help="Dossier de sortie."),
    resample_hz: float = typer.Option(1.0, "--resample-hz", help="Fréquence de rééchantillonnage (Hz)."),
    smooth: str = typer.Option("median", "--smooth", help="Méthode de lissage: none, median, sgolay, ema."),
    window: int = typer.Option(5, "--window", "-w", help="Taille de la fenêtre de lissage."),
    event_threshold_g: float = typer.Option(0.25, "--event-threshold-g", help="Seuil g pour détecter les événements."),
    min_event_seconds: float = typer.Option(2.0, "--min-event-seconds", help="Durée min d'un événement (s)."),
    max_speed_jump_mps: float = typer.Option(25.0, "--max-speed-jump-mps", help="Saut de vitesse max (m/s) avant rejet."),
    plot: bool = typer.Option(True, "--plot/--no-plot", help="Générer le graphique PNG."),
    interactive: bool = typer.Option(False, "--interactive/--no-interactive", help="Générer le graphique Plotly HTML."),
    export_json: bool = typer.Option(False, "--export-json/--no-export-json", help="Exporter les événements en JSON."),
    fmt: str = typer.Option("auto", "--format", "-f", help="Format d'entrée: auto, mp4, gpx, csv."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Activer les logs détaillés."),
) -> None:
    """Analyser les données GPS et calculer les G-forces longitudinales."""
    _setup_logging(verbose)
    df = _load_data(path, fmt)
    _run_pipeline(
        df,
        resample_hz=resample_hz,
        smooth=smooth,
        window=window,
        max_speed_jump_mps=max_speed_jump_mps,
        event_threshold_g=event_threshold_g,
        min_event_seconds=min_event_seconds,
        out=out,
        plot=plot,
        interactive=interactive,
        export_json=export_json,
    )


@app.command()
def demo(
    out: Path = typer.Option(Path("./out"), "--out", "-o", help="Dossier de sortie."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Lancer une analyse de démonstration avec des données synthétiques."""
    _setup_logging(verbose)
    from gpsgforce.sample import generate_sample_data

    console.print("[bold cyan]Génération de données synthétiques (10 min de conduite)…[/bold cyan]")
    df = generate_sample_data()
    _run_pipeline(
        df,
        resample_hz=1.0,
        smooth="median",
        window=5,
        max_speed_jump_mps=25.0,
        event_threshold_g=0.25,
        min_event_seconds=2.0,
        out=out,
        plot=True,
        interactive=True,
        export_json=True,
    )


@app.command()
def serve(
    port: int = typer.Option(8000, "--port", "-p", help="Port du serveur web."),
    host: str = typer.Option("127.0.0.1", "--host", help="Adresse d'écoute."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Démarrer l'interface web (FastAPI)."""
    _setup_logging(verbose)
    import uvicorn

    console.print(f"[bold cyan]Démarrage du serveur web sur http://{host}:{port}[/bold cyan]")
    uvicorn.run("gpsgforce.web.app:webapp", host=host, port=port, reload=False)


@app.command()
def batch(
    folder: Path = typer.Argument(..., help="Dossier contenant les MP4 dashcam."),
    out: Path = typer.Option(None, "--out", "-o", help="Dossier de sortie (défaut : <folder>/gforce_results)."),
    resample_hz: float = typer.Option(1.0, "--hz", help="Fréquence de rééchantillonnage (Hz)."),
    smooth: str = typer.Option("median", "--smooth", "-s", help="Méthode de lissage."),
    window: int = typer.Option(5, "--window", "-w", help="Taille de la fenêtre de lissage."),
    event_threshold_g: float = typer.Option(0.25, "--threshold", "-t", help="Seuil G pour les événements."),
    min_event_seconds: float = typer.Option(2.0, "--min-event", help="Durée min d'événement (s)."),
    max_speed_jump_mps: float = typer.Option(25.0, "--max-jump", help="Saut de vitesse max (m/s)."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Analyser tous les MP4 d'un dossier et générer un manifest pour le dashboard."""
    _setup_logging(verbose)
    from gpsgforce.batch import batch_process

    if out is None:
        out = folder / "gforce_results"

    batch_process(
        input_folder=folder,
        output_folder=out,
        resample_hz=resample_hz,
        smooth=smooth,
        window=window,
        event_threshold_g=event_threshold_g,
        min_event_seconds=min_event_seconds,
        max_speed_jump_mps=max_speed_jump_mps,
    )


@app.command()
def dashboard(
    data_dir: Path = typer.Argument(..., help="Dossier gforce_results contenant manifest.json."),
    port: int = typer.Option(8001, "--port", "-p", help="Port du serveur web."),
    host: str = typer.Option("127.0.0.1", "--host", help="Adresse d'écoute."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Lancer le dashboard web pour parcourir tous les clips analysés."""
    _setup_logging(verbose)
    import uvicorn

    from gpsgforce.dashboard import dashboard as dash_app, configure

    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        console.print(f"[red]manifest.json introuvable dans {data_dir}[/red]")
        console.print("[dim]Lancez d'abord : gpsgforce batch <dossier_mp4>[/dim]")
        raise typer.Exit(1)

    configure(data_dir)
    console.print(f"[bold cyan]Dashboard sur http://{host}:{port}[/bold cyan]")
    console.print(f"[dim]Données : {data_dir}[/dim]")
    uvicorn.run(dash_app, host=host, port=port, reload=False)


@app.command()
def map(
    source: Path = typer.Argument(..., help="Dossier de MP4+ ou dossier gforce_results (avec manifest.json)."),
    out: Path = typer.Option(None, "--out", "-o", help="Fichier de sortie HTML (défaut : gps_map.html dans le dossier source)."),
    max_speed_jump_mps: float = typer.Option(25.0, "--max-jump", help="Saut de vitesse max (m/s)."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Générer une carte interactive de tous les tracés GPS.

    Accepte soit un dossier de MP4 (extraction directe), soit un dossier
    gforce_results existant (utilise les traces sauvegardées).
    """
    _setup_logging(verbose)
    from gpsgforce.gps_map import extract_all_traces, generate_map_html, traces_from_manifest

    manifest_path = source / "manifest.json"

    if manifest_path.is_file():
        console.print(f"[cyan]Chargement des traces depuis {manifest_path}…[/cyan]")
        traces = traces_from_manifest(manifest_path)
        if not traces:
            console.print("[yellow]Aucune trace GPS trouvée dans le manifest.[/yellow]")
            console.print("[cyan]Extraction directe depuis les MP4…[/cyan]")
            # Try finding MP4 parent folder
            traces = extract_all_traces(source.parent if source.name == "gforce_results" else source, max_speed_jump_mps=max_speed_jump_mps)
    else:
        console.print(f"[cyan]Extraction GPS de tous les MP4 dans {source}…[/cyan]")
        traces = extract_all_traces(source, max_speed_jump_mps=max_speed_jump_mps)

    if not traces:
        console.print("[red]Aucune trace GPS trouvée.[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]{len(traces)} traces GPS extraites[/cyan]")

    if out is None:
        out = source / "gps_map.html"

    map_path = generate_map_html(traces, out_path=out)
    console.print(f"[bold green]✓ Carte GPS générée → {map_path}[/bold green]")
    console.print(f"[dim]Ouvrez le fichier dans un navigateur pour l'explorer[/dim]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
