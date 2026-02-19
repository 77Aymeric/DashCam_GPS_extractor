"""Minimal FastAPI web application for GPS G-Force analysis.

Start with::

    gpsgforce serve --port 8000

Then open http://127.0.0.1:8000 in a browser.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

webapp = FastAPI(title="GPS G-Force Analyzer")

_TEMPLATE_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))

# Session storage (in-memory for MVP)
_RESULTS_DIR = Path(tempfile.gettempdir()) / "gpsgforce_results"
_RESULTS_DIR.mkdir(exist_ok=True)


@webapp.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main upload page."""
    return templates.TemplateResponse("index.html", {"request": request})


@webapp.post("/analyze")
async def analyze(
    request: Request,
    files: list[UploadFile] = File(...),
    resample_hz: float = Form(1.0),
    smooth: str = Form("median"),
    window: int = Form(5),
    event_threshold_g: float = Form(0.25),
    min_event_seconds: float = Form(2.0),
    max_speed_jump_mps: float = Form(25.0),
):
    """Process uploaded file(s) and return results."""
    import pandas as pd

    from gpsgforce.accel import compute_acceleration
    from gpsgforce.events import detect_events
    from gpsgforce.io_csv import load_csv
    from gpsgforce.io_gpx import load_gpx
    from gpsgforce.io_mp4 import extract_gps_from_mp4
    from gpsgforce.plots import save_plotly_chart
    from gpsgforce.preprocess import preprocess
    from gpsgforce.report import export_csv, export_events_json

    session_id = str(uuid.uuid4())[:8]
    session_dir = _RESULTS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded files and parse
    frames: list[pd.DataFrame] = []
    for f in files:
        tmp_path = session_dir / f.filename
        content = await f.read()
        tmp_path.write_bytes(content)

        ext = tmp_path.suffix.lower()
        try:
            if ext in (".mp4", ".mov"):
                df = extract_gps_from_mp4(tmp_path)
            elif ext == ".gpx":
                df = load_gpx(tmp_path)
            elif ext == ".csv":
                df = load_csv(tmp_path)
            else:
                continue
        except Exception as exc:
            return JSONResponse(
                {"error": f"Erreur lors du traitement de {f.filename}: {exc}"},
                status_code=400,
            )

        if not df.empty:
            frames.append(df)

    if not frames:
        return JSONResponse({"error": "Aucune donnée GPS trouvée dans les fichiers."}, status_code=400)

    merged = pd.concat(frames, ignore_index=True)
    merged.sort_values("timestamp", inplace=True)
    merged.drop_duplicates(subset="timestamp", keep="first", inplace=True)
    merged.reset_index(drop=True, inplace=True)

    # Pipeline
    df = preprocess(
        merged,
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

    # Save outputs
    csv_path = export_csv(df, session_dir / "gforce_data.csv")
    json_path = export_events_json(events, session_dir / "events.json")
    html_path = save_plotly_chart(df, events, session_dir / "gforce_interactive.html")

    # Generate GPS trace map if we have coordinates
    gps_map_path = None
    if "lat" in df.columns and "lon" in df.columns:
        from gpsgforce.gps_map import generate_map_html

        trace_df = df[(df["lat"].abs() > 0.1) & (df["lon"].abs() > 0.1)]
        if len(trace_df) >= 2:
            speed_col = "speed_kmh" if "speed_kmh" in trace_df.columns else None
            trace_data = [{
                "filename": "Upload",
                "stem": session_id,
                "date": str(trace_df["timestamp"].iloc[0].date()),
                "start_time": trace_df["timestamp"].iloc[0].isoformat(),
                "end_time": trace_df["timestamp"].iloc[-1].isoformat(),
                "duration_s": round((trace_df["timestamp"].iloc[-1] - trace_df["timestamp"].iloc[0]).total_seconds(), 1),
                "points": len(trace_df),
                "max_speed_kmh": round(float(trace_df[speed_col].max()), 1) if speed_col else 0.0,
                "avg_speed_kmh": round(float(trace_df[speed_col].mean()), 1) if speed_col else 0.0,
                "lats": trace_df["lat"].tolist(),
                "lons": trace_df["lon"].tolist(),
                "speeds": [round(s, 1) for s in (trace_df[speed_col].values.tolist() if speed_col else [0.0] * len(trace_df))],
            }]
            gps_map_path = generate_map_html(trace_data, out_path=session_dir / "gps_map.html")

    # Compute summary stats
    import numpy as np

    g_col = "accel_robust_g" if "accel_robust_g" in df.columns else "accel_g"
    g = df[g_col].values
    duration = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds()

    summary = {
        "session_id": session_id,
        "points": len(df),
        "duration_s": round(duration, 1),
        "max_braking_g": round(float(np.min(g)), 3),
        "max_accel_g": round(float(np.max(g)), 3),
        "p95_abs_g": round(float(np.percentile(np.abs(g), 95)), 3),
        "braking_events": len([e for e in events if e.event_type == "braking"]),
        "accel_events": len([e for e in events if e.event_type == "acceleration"]),
        "top_events": [e.to_dict() for e in events[:5]],
        "files": {
            "csv": f"/results/{session_id}/gforce_data.csv",
            "json": f"/results/{session_id}/events.json",
            "plot": f"/results/{session_id}/gforce_interactive.html",
            "map": f"/results/{session_id}/gps_map.html" if gps_map_path else None,
        },
    }

    return templates.TemplateResponse(
        "index.html",
        {"request": request, "results": summary},
    )


@webapp.get("/results/{session_id}/{filename}")
async def get_result_file(session_id: str, filename: str):
    """Serve a result file."""
    file_path = _RESULTS_DIR / session_id / filename
    if not file_path.is_file():
        return JSONResponse({"error": "Fichier non trouvé."}, status_code=404)
    media_type = {
        ".csv": "text/csv",
        ".json": "application/json",
        ".html": "text/html",
        ".png": "image/png",
    }.get(file_path.suffix, "application/octet-stream")
    return FileResponse(file_path, media_type=media_type, filename=filename)
