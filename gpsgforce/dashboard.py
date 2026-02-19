"""Dashboard web app — browse all processed clips with filters and sorting."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from gpsgforce.gps_map import generate_map_html, traces_from_manifest

dashboard = FastAPI(title="GPS G-Force Dashboard")

# Will be set at startup
_DATA_DIR: Path = Path(".")
_MANIFEST: dict = {}


def configure(data_dir: Path):
    """Load manifest and configure static files."""
    global _DATA_DIR, _MANIFEST
    _DATA_DIR = data_dir
    manifest_path = data_dir / "manifest.json"
    if manifest_path.is_file():
        _MANIFEST = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        _MANIFEST = {"clips": [], "total_files": 0, "processed": 0, "errors": 0}


@dashboard.get("/", response_class=HTMLResponse)
async def index(
    request: Request,
    sort: str = Query("date", description="Sort by: date, speed, accel, braking, events"),
    order: str = Query("desc", description="asc or desc"),
    date: str = Query("", description="Filter by date YYYY-MM-DD"),
    min_speed: float = Query(0, description="Min max-speed km/h"),
    min_g: float = Query(0, description="Min |g| force"),
):
    """Serve the dashboard page with all clips."""
    clips = list(_MANIFEST.get("clips", []))

    # Filters
    if date:
        clips = [c for c in clips if c["date"] == date]
    if min_speed > 0:
        clips = [c for c in clips if c["max_speed_kmh"] >= min_speed]
    if min_g > 0:
        clips = [c for c in clips if c["max_abs_g"] >= min_g]

    # Sort
    sort_keys = {
        "date": lambda c: c["start_time"],
        "speed": lambda c: c["max_speed_kmh"],
        "accel": lambda c: c["max_accel_g"],
        "braking": lambda c: abs(c["max_braking_g"]),
        "events": lambda c: c["num_events"],
        "g": lambda c: c["max_abs_g"],
    }
    key_fn = sort_keys.get(sort, sort_keys["date"])
    clips.sort(key=key_fn, reverse=(order == "desc"))

    # Gather unique dates for filter dropdown
    all_clips = _MANIFEST.get("clips", [])
    dates = sorted(set(c["date"] for c in all_clips), reverse=True)

    # Global stats
    if all_clips:
        global_max_speed = max(c["max_speed_kmh"] for c in all_clips)
        global_max_g = max(c["max_abs_g"] for c in all_clips)
        total_events = sum(c["num_events"] for c in all_clips)
        total_duration = sum(c["duration_s"] for c in all_clips)
    else:
        global_max_speed = global_max_g = total_events = total_duration = 0

    html = _render_dashboard(
        clips=clips,
        dates=dates,
        current_sort=sort,
        current_order=order,
        current_date=date,
        current_min_speed=min_speed,
        current_min_g=min_g,
        total_files=_MANIFEST.get("total_files", 0),
        processed=_MANIFEST.get("processed", 0),
        errors=_MANIFEST.get("errors", 0),
        global_max_speed=global_max_speed,
        global_max_g=global_max_g,
        total_events=total_events,
        total_duration=total_duration,
    )
    return HTMLResponse(content=html)


@dashboard.get("/clip/{stem}/{filename}")
async def serve_clip_file(stem: str, filename: str):
    """Serve a clip result file (HTML plot, JSON, CSV)."""
    file_path = _DATA_DIR / "clips" / stem / filename
    if not file_path.is_file():
        return JSONResponse({"error": "Fichier non trouvé"}, status_code=404)
    media_type = {
        ".html": "text/html",
        ".json": "application/json",
        ".csv": "text/csv",
    }.get(file_path.suffix, "application/octet-stream")
    return FileResponse(file_path, media_type=media_type)


@dashboard.get("/api/clips")
async def api_clips(
    sort: str = Query("date"),
    order: str = Query("desc"),
    date: str = Query(""),
    min_speed: float = Query(0),
    min_g: float = Query(0),
):
    """JSON API for clips."""
    clips = list(_MANIFEST.get("clips", []))
    if date:
        clips = [c for c in clips if c["date"] == date]
    if min_speed > 0:
        clips = [c for c in clips if c["max_speed_kmh"] >= min_speed]
    if min_g > 0:
        clips = [c for c in clips if c["max_abs_g"] >= min_g]

    sort_keys = {
        "date": lambda c: c["start_time"],
        "speed": lambda c: c["max_speed_kmh"],
        "accel": lambda c: c["max_accel_g"],
        "braking": lambda c: abs(c["max_braking_g"]),
        "events": lambda c: c["num_events"],
        "g": lambda c: c["max_abs_g"],
    }
    key_fn = sort_keys.get(sort, sort_keys["date"])
    clips.sort(key=key_fn, reverse=(order == "desc"))
    return {"clips": clips, "count": len(clips)}


@dashboard.get("/map", response_class=HTMLResponse)
async def gps_map_page():
    """Serve the interactive GPS map page."""
    # Try serving pre-generated map
    map_file = _DATA_DIR / "gps_map.html"
    if map_file.is_file():
        return HTMLResponse(content=map_file.read_text(encoding="utf-8"))

    # Generate on-the-fly from manifest
    manifest_path = _DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        return HTMLResponse("<h1>Aucune donnée GPS</h1>", status_code=404)

    traces = traces_from_manifest(manifest_path)
    if not traces:
        return HTMLResponse("<h1>Aucune trace GPS trouvée</h1><p>Relancez le batch pour générer les traces.</p>", status_code=404)

    map_path = generate_map_html(traces, out_path=map_file)
    return HTMLResponse(content=map_path.read_text(encoding="utf-8"))


@dashboard.get("/api/gps-traces")
async def api_gps_traces(
    date: str = Query("", description="Filter by date YYYY-MM-DD"),
):
    """JSON API for GPS traces."""
    manifest_path = _DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        return {"traces": [], "count": 0}

    traces = traces_from_manifest(manifest_path)
    if date:
        traces = [t for t in traces if t.get("date") == date]

    # Strip heavy coordinate data for listing
    light = []
    for t in traces:
        light.append({
            "filename": t.get("filename", ""),
            "stem": t.get("stem", ""),
            "date": t.get("date", ""),
            "start_time": t.get("start_time", ""),
            "end_time": t.get("end_time", ""),
            "duration_s": t.get("duration_s", 0),
            "max_speed_kmh": t.get("max_speed_kmh", 0),
            "avg_speed_kmh": t.get("avg_speed_kmh", 0),
            "points": t.get("points", 0),
        })
    return {"traces": light, "count": len(light)}


@dashboard.get("/map/regenerate")
async def regenerate_map():
    """Force regeneration of the GPS map."""
    manifest_path = _DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        return JSONResponse({"error": "Pas de manifest"}, status_code=404)

    traces = traces_from_manifest(manifest_path)
    map_path = generate_map_html(traces, out_path=_DATA_DIR / "gps_map.html")
    return JSONResponse({"status": "ok", "path": str(map_path), "traces": len(traces)})


def _render_dashboard(
    *,
    clips: list[dict],
    dates: list[str],
    current_sort: str,
    current_order: str,
    current_date: str,
    current_min_speed: float,
    current_min_g: float,
    total_files: int,
    processed: int,
    errors: int,
    global_max_speed: float,
    global_max_g: float,
    total_events: int,
    total_duration: float,
) -> str:
    """Render the full dashboard HTML."""

    # Build date options
    date_options = '<option value="">Toutes les dates</option>\n'
    for d in dates:
        sel = "selected" if d == current_date else ""
        date_options += f'<option value="{d}" {sel}>{d}</option>\n'

    # Build sort options
    sort_opts_def = [
        ("date", "Date"),
        ("speed", "Vitesse max"),
        ("accel", "Accélération max"),
        ("braking", "Freinage max"),
        ("g", "|G| max"),
        ("events", "Nb événements"),
    ]
    sort_options = ""
    for val, label in sort_opts_def:
        sel = "selected" if val == current_sort else ""
        sort_options += f'<option value="{val}" {sel}>{label}</option>\n'

    # Build clip cards
    clip_cards = ""
    for c in clips:
        # Determine color classes for badges
        speed_class = "badge-high" if c["max_speed_kmh"] > 80 else ("badge-med" if c["max_speed_kmh"] > 50 else "badge-low")
        g_class = "badge-high" if c["max_abs_g"] > 0.4 else ("badge-med" if c["max_abs_g"] > 0.2 else "badge-low")
        
        events_html = ""
        if c["braking_events"] > 0:
            events_html += f'<span class="badge badge-brake">🛑 {c["braking_events"]} freinages</span> '
        if c["accel_events"] > 0:
            events_html += f'<span class="badge badge-accel">🚀 {c["accel_events"]} accélérations</span> '
        if c["num_events"] == 0:
            events_html = '<span class="badge badge-none">Aucun événement</span>'

        start_time = c["start_time"].split("T")[1][:8] if "T" in c["start_time"] else ""
        end_time = c["end_time"].split("T")[1][:8] if "T" in c["end_time"] else ""

        clip_cards += f"""
        <div class="clip-card" 
             data-speed="{c['max_speed_kmh']}" 
             data-g="{c['max_abs_g']}"
             data-date="{c['date']}">
            <div class="clip-header">
                <div class="clip-date">{c['date']}</div>
                <div class="clip-time">{start_time} → {end_time}</div>
                <div class="clip-duration">{c['duration_s']}s</div>
            </div>
            <div class="clip-filename">{c['filename']}</div>
            <div class="clip-stats">
                <div class="stat">
                    <span class="stat-label">Vitesse max</span>
                    <span class="stat-value {speed_class}">{c['max_speed_kmh']} km/h</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Vitesse moy</span>
                    <span class="stat-value">{c['avg_speed_kmh']} km/h</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Accélération</span>
                    <span class="stat-value {g_class}">+{c['max_accel_g']}g</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Freinage</span>
                    <span class="stat-value {g_class}">{c['max_braking_g']}g</span>
                </div>
                <div class="stat">
                    <span class="stat-label">|G| max</span>
                    <span class="stat-value {g_class}">{c['max_abs_g']}g</span>
                </div>
                <div class="stat">
                    <span class="stat-label">P95 |G|</span>
                    <span class="stat-value">{c['p95_abs_g']}g</span>
                </div>
            </div>
            <div class="clip-events">{events_html}</div>
            <a href="/clip/{c['stem']}/gforce_interactive.html" target="_blank" class="clip-link">
                📊 Voir le graphique interactif
            </a>
        </div>
        """

    # Format total duration
    hours = int(total_duration // 3600)
    mins = int((total_duration % 3600) // 60)
    duration_str = f"{hours}h{mins:02d}" if hours > 0 else f"{mins}min"

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPS G-Force Dashboard</title>
<style>
    :root {{
        --bg: #0d1117;
        --surface: #161b22;
        --surface2: #21262d;
        --border: #30363d;
        --text: #e6edf3;
        --text-dim: #8b949e;
        --accent: #58a6ff;
        --green: #3fb950;
        --red: #f85149;
        --orange: #d29922;
        --purple: #bc8cff;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
        background: var(--bg);
        color: var(--text);
        min-height: 100vh;
    }}
    .header {{
        background: var(--surface);
        border-bottom: 1px solid var(--border);
        padding: 1.5rem 2rem;
    }}
    .header h1 {{
        font-size: 1.6rem;
        margin-bottom: 0.3rem;
    }}
    .header p {{
        color: var(--text-dim);
        font-size: 0.9rem;
    }}
    .global-stats {{
        display: flex;
        gap: 1.5rem;
        padding: 1rem 2rem;
        background: var(--surface);
        border-bottom: 1px solid var(--border);
        flex-wrap: wrap;
    }}
    .global-stat {{
        background: var(--surface2);
        border-radius: 8px;
        padding: 0.8rem 1.2rem;
        min-width: 140px;
    }}
    .global-stat .gs-value {{
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--accent);
    }}
    .global-stat .gs-label {{
        font-size: 0.75rem;
        color: var(--text-dim);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .controls {{
        display: flex;
        gap: 1rem;
        padding: 1rem 2rem;
        background: var(--surface);
        border-bottom: 1px solid var(--border);
        flex-wrap: wrap;
        align-items: end;
    }}
    .control-group {{
        display: flex;
        flex-direction: column;
        gap: 0.3rem;
    }}
    .control-group label {{
        font-size: 0.75rem;
        color: var(--text-dim);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .control-group select, .control-group input {{
        background: var(--surface2);
        border: 1px solid var(--border);
        color: var(--text);
        padding: 0.5rem 0.8rem;
        border-radius: 6px;
        font-size: 0.9rem;
        min-width: 130px;
    }}
    .control-group select:focus, .control-group input:focus {{
        outline: none;
        border-color: var(--accent);
    }}
    .btn {{
        background: var(--accent);
        color: #000;
        border: none;
        padding: 0.5rem 1.2rem;
        border-radius: 6px;
        font-size: 0.9rem;
        font-weight: 600;
        cursor: pointer;
        align-self: end;
    }}
    .btn:hover {{ opacity: 0.9; }}
    .btn-reset {{
        background: var(--surface2);
        color: var(--text);
        border: 1px solid var(--border);
    }}
    .nav-bar {{
        display: flex;
        gap: 0.5rem;
        padding: 0.6rem 2rem;
        background: var(--surface);
        border-bottom: 1px solid var(--border);
    }}
    .nav-bar a {{
        padding: 0.5rem 1.2rem;
        border-radius: 6px;
        color: var(--text);
        text-decoration: none;
        font-size: 0.9rem;
        font-weight: 500;
        transition: background 0.15s;
    }}
    .nav-bar a:hover {{ background: var(--surface2); }}
    .nav-bar a.active {{
        background: var(--accent);
        color: #000;
        font-weight: 600;
    }}
    .results-header {{
        padding: 1rem 2rem;
        color: var(--text-dim);
        font-size: 0.9rem;
    }}
    .clips-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
        gap: 1rem;
        padding: 0 2rem 2rem;
    }}
    .clip-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1.2rem;
        transition: border-color 0.2s;
    }}
    .clip-card:hover {{
        border-color: var(--accent);
    }}
    .clip-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }}
    .clip-date {{
        font-weight: 600;
        color: var(--accent);
    }}
    .clip-time {{
        color: var(--text-dim);
        font-size: 0.85rem;
    }}
    .clip-duration {{
        background: var(--surface2);
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-size: 0.8rem;
        color: var(--text-dim);
    }}
    .clip-filename {{
        font-family: monospace;
        font-size: 0.8rem;
        color: var(--text-dim);
        margin-bottom: 0.8rem;
        word-break: break-all;
    }}
    .clip-stats {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.5rem;
        margin-bottom: 0.8rem;
    }}
    .stat {{
        display: flex;
        flex-direction: column;
    }}
    .stat-label {{
        font-size: 0.7rem;
        color: var(--text-dim);
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }}
    .stat-value {{
        font-size: 1rem;
        font-weight: 600;
    }}
    .badge-high {{ color: var(--red); }}
    .badge-med {{ color: var(--orange); }}
    .badge-low {{ color: var(--green); }}
    .clip-events {{
        margin-bottom: 0.8rem;
    }}
    .badge {{
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 500;
    }}
    .badge-brake {{
        background: rgba(248, 81, 73, 0.15);
        color: var(--red);
    }}
    .badge-accel {{
        background: rgba(63, 185, 80, 0.15);
        color: var(--green);
    }}
    .badge-none {{
        background: var(--surface2);
        color: var(--text-dim);
    }}
    .clip-link {{
        display: block;
        text-align: center;
        padding: 0.6rem;
        background: var(--surface2);
        border-radius: 6px;
        color: var(--accent);
        text-decoration: none;
        font-size: 0.9rem;
        font-weight: 500;
        transition: background 0.2s;
    }}
    .clip-link:hover {{
        background: var(--border);
    }}
    .footer {{
        text-align: center;
        padding: 2rem;
        color: var(--text-dim);
        font-size: 0.8rem;
    }}
    @media (max-width: 600px) {{
        .clips-grid {{ grid-template-columns: 1fr; padding: 0 1rem 1rem; }}
        .controls {{ padding: 1rem; }}
        .global-stats {{ padding: 0.8rem 1rem; }}
    }}
</style>
</head>
<body>
    <div class="header">
        <h1>🏎️ GPS G-Force Dashboard</h1>
        <p>Analyse de {processed} clips dashcam — {total_files} fichiers scannés</p>
    </div>

    <div class="nav-bar">
        <a href="/" class="active">📊 Dashboard</a>
        <a href="/map">🗺️ Carte GPS</a>
    </div>

    <div class="global-stats">
        <div class="global-stat">
            <div class="gs-value">{processed}</div>
            <div class="gs-label">Clips analysés</div>
        </div>
        <div class="global-stat">
            <div class="gs-value">{duration_str}</div>
            <div class="gs-label">Durée totale</div>
        </div>
        <div class="global-stat">
            <div class="gs-value">{global_max_speed} km/h</div>
            <div class="gs-label">Vitesse max</div>
        </div>
        <div class="global-stat">
            <div class="gs-value">{global_max_g}g</div>
            <div class="gs-label">|G| max</div>
        </div>
        <div class="global-stat">
            <div class="gs-value">{total_events}</div>
            <div class="gs-label">Événements</div>
        </div>
        <div class="global-stat">
            <div class="gs-value">{errors}</div>
            <div class="gs-label">Erreurs</div>
        </div>
    </div>

    <form class="controls" method="get" action="/">
        <div class="control-group">
            <label>Trier par</label>
            <select name="sort">
                {sort_options}
            </select>
        </div>
        <div class="control-group">
            <label>Ordre</label>
            <select name="order">
                <option value="desc" {"selected" if current_order == "desc" else ""}>Décroissant</option>
                <option value="asc" {"selected" if current_order == "asc" else ""}>Croissant</option>
            </select>
        </div>
        <div class="control-group">
            <label>Date</label>
            <select name="date">
                {date_options}
            </select>
        </div>
        <div class="control-group">
            <label>Vitesse min (km/h)</label>
            <input type="number" name="min_speed" value="{current_min_speed}" min="0" step="5">
        </div>
        <div class="control-group">
            <label>|G| min</label>
            <input type="number" name="min_g" value="{current_min_g}" min="0" step="0.05">
        </div>
        <button type="submit" class="btn">Filtrer</button>
        <a href="/" class="btn btn-reset">Réinitialiser</a>
    </form>

    <div class="results-header">
        {len(clips)} clip{"s" if len(clips) != 1 else ""} affiché{"s" if len(clips) != 1 else ""}
    </div>

    <div class="clips-grid">
        {clip_cards}
    </div>

    <div class="footer">
        GPS G-Force Dashboard — Approximation basée sur dv/dt (GPS 1 Hz) — Pas un instrument de mesure certifié
    </div>
</body>
</html>"""
