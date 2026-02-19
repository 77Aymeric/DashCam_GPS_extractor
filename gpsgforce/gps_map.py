"""Generate interactive GPS trace maps using Leaflet.js (no extra dependency).

Produces a standalone HTML file that displays all GPS tracks on an
OpenStreetMap basemap with speed-based colouring, per-clip popups, and a
summary sidebar.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _speed_to_colour(speed_kmh: float, max_speed: float = 130.0) -> str:
    """Map a speed value to a green → yellow → red hex colour."""
    ratio = min(speed_kmh / max(max_speed, 1), 1.0)
    # green (0) → yellow (0.5) → red (1)
    if ratio < 0.5:
        r = int(255 * (ratio * 2))
        g = 255
    else:
        r = 255
        g = int(255 * (1 - (ratio - 0.5) * 2))
    return f"#{r:02x}{g:02x}00"


def _segment_colours(lats: list, lons: list, speeds: list, max_speed: float) -> list[dict]:
    """Split a track into segments of similar colour for efficient rendering."""
    if len(lats) < 2:
        return []

    segments: list[dict] = []
    step = max(1, len(lats) // 500)  # downsample very long tracks

    for i in range(0, len(lats) - 1, step):
        j = min(i + step, len(lats) - 1)
        avg_speed = float(np.mean(speeds[i : j + 1]))
        segments.append(
            {
                "coords": [[lats[i], lons[i]], [lats[j], lons[j]]],
                "color": _speed_to_colour(avg_speed, max_speed),
                "speed": round(avg_speed, 1),
            }
        )
    return segments


# ---------------------------------------------------------------------------
# Extract GPS traces from MP4 files
# ---------------------------------------------------------------------------

def extract_all_traces(
    input_folder: Path,
    *,
    max_speed_jump_mps: float = 25.0,
) -> list[dict]:
    """Scan *input_folder* for MP4 files and extract GPS traces.

    Returns a list of dicts, each with keys:
        ``filename``, ``stem``, ``date``, ``start_time``, ``end_time``,
        ``duration_s``, ``points``, ``max_speed_kmh``, ``avg_speed_kmh``,
        ``lats``, ``lons``, ``speeds``, ``timestamps``.
    """
    from gpsgforce.io_mp4 import extract_gps_from_mp4

    mp4s = sorted(p for p in input_folder.rglob("*.MP4") if not p.name.startswith("._"))
    mp4s += sorted(
        p for p in input_folder.rglob("*.mp4") if not p.name.startswith("._") and p not in mp4s
    )

    traces: list[dict] = []
    for mp4_path in mp4s:
        try:
            df = extract_gps_from_mp4(mp4_path)
            if df.empty or "lat" not in df.columns or "lon" not in df.columns:
                continue

            # Basic quality filter: drop rows with 0,0 coords
            df = df[(df["lat"].abs() > 0.1) & (df["lon"].abs() > 0.1)].copy()
            if len(df) < 2:
                continue

            # Speed jump filter
            if "speed_mps" in df.columns:
                speed_diff = df["speed_mps"].diff().abs()
                df = df[speed_diff.fillna(0) <= max_speed_jump_mps]
                if len(df) < 2:
                    continue

            speed_kmh = (df["speed_mps"] * 3.6).values if "speed_mps" in df.columns else np.zeros(len(df))
            start_ts = df["timestamp"].iloc[0]
            end_ts = df["timestamp"].iloc[-1]
            duration = (end_ts - start_ts).total_seconds()

            traces.append(
                {
                    "filename": mp4_path.name,
                    "stem": mp4_path.stem,
                    "date": start_ts.strftime("%Y-%m-%d"),
                    "start_time": start_ts.isoformat(),
                    "end_time": end_ts.isoformat(),
                    "duration_s": round(duration, 1),
                    "points": len(df),
                    "max_speed_kmh": round(float(np.nanmax(speed_kmh)), 1),
                    "avg_speed_kmh": round(float(np.nanmean(speed_kmh)), 1),
                    "lats": df["lat"].tolist(),
                    "lons": df["lon"].tolist(),
                    "speeds": [round(s, 1) for s in speed_kmh.tolist()],
                }
            )
        except Exception as exc:
            logger.warning("Impossible d'extraire GPS de %s: %s", mp4_path.name, exc)

    return traces


def traces_from_manifest(manifest_path: Path, clips_dir: Path | None = None) -> list[dict]:
    """Build lightweight traces from an existing manifest + re-read MP4 GPS data.

    If *clips_dir* contains per-clip ``gps_trace.json`` files (written by
    the updated batch processor) those are used directly.  Otherwise the
    function falls back to the manifest lat/lon summary (start/end only).
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_dir = manifest_path.parent
    clips = manifest.get("clips", [])

    traces: list[dict] = []
    for clip in clips:
        stem = clip.get("stem", "")
        trace_file = data_dir / "clips" / stem / "gps_trace.json"
        if trace_file.is_file():
            trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
            traces.append(trace_data)
        elif "lats" in clip and clip["lats"]:
            traces.append(clip)
    return traces


# ---------------------------------------------------------------------------
# HTML map generation
# ---------------------------------------------------------------------------

def generate_map_html(
    traces: list[dict],
    out_path: Path | str = "gps_map.html",
    title: str = "GPS Traces — Tous les trajets",
) -> Path:
    """Generate a standalone interactive Leaflet map with all GPS traces.

    Parameters
    ----------
    traces : list[dict]
        Each dict must have ``lats``, ``lons``, ``speeds`` lists plus metadata
        (``filename``, ``date``, ``max_speed_kmh``, etc.).
    out_path : Path or str
        Output HTML file path.
    title : str
        Page title.

    Returns
    -------
    Path
        Path to generated file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Calculate overall bounds
    all_lats: list[float] = []
    all_lons: list[float] = []
    global_max_speed = 0.0
    total_points = 0
    total_distance_km = 0.0

    for t in traces:
        lats = t.get("lats", [])
        lons = t.get("lons", [])
        all_lats.extend(lats)
        all_lons.extend(lons)
        global_max_speed = max(global_max_speed, t.get("max_speed_kmh", 0))
        total_points += t.get("points", len(lats))

        # Approximate distance
        for i in range(1, len(lats)):
            total_distance_km += _haversine_km(lats[i - 1], lons[i - 1], lats[i], lons[i])

    if not all_lats:
        logger.warning("Aucune trace GPS à afficher.")
        # Generate empty map
        center_lat, center_lon = 46.6, 2.3  # France center
        zoom = 6
    else:
        center_lat = (min(all_lats) + max(all_lats)) / 2
        center_lon = (min(all_lons) + max(all_lons)) / 2
        zoom = _auto_zoom(all_lats, all_lons)

    # Prepare trace data for JS (downsampled for performance)
    js_traces = []
    dates = set()
    for t in traces:
        lats = t.get("lats", [])
        lons = t.get("lons", [])
        speeds = t.get("speeds", [0.0] * len(lats))
        dates.add(t.get("date", ""))

        # Downsample if too many points (keep start/end)
        if len(lats) > 300:
            step = len(lats) // 300
            idx = list(range(0, len(lats), step))
            if idx[-1] != len(lats) - 1:
                idx.append(len(lats) - 1)
            lats = [lats[i] for i in idx]
            lons = [lons[i] for i in idx]
            speeds = [speeds[i] for i in idx]

        js_traces.append(
            {
                "filename": t.get("filename", ""),
                "stem": t.get("stem", ""),
                "date": t.get("date", ""),
                "start_time": t.get("start_time", ""),
                "end_time": t.get("end_time", ""),
                "duration_s": t.get("duration_s", 0),
                "max_speed_kmh": t.get("max_speed_kmh", 0),
                "avg_speed_kmh": t.get("avg_speed_kmh", 0),
                "points": t.get("points", len(lats)),
                "lats": lats,
                "lons": lons,
                "speeds": speeds,
            }
        )

    dates_list = sorted(dates, reverse=True)
    total_duration_s = sum(t.get("duration_s", 0) for t in traces)
    hours = int(total_duration_s // 3600)
    mins = int((total_duration_s % 3600) // 60)
    duration_str = f"{hours}h{mins:02d}" if hours > 0 else f"{mins}min"

    html = _MAP_TEMPLATE.format(
        title=title,
        center_lat=center_lat,
        center_lon=center_lon,
        zoom=zoom,
        traces_json=json.dumps(js_traces, ensure_ascii=False),
        global_max_speed=round(global_max_speed, 1),
        total_traces=len(traces),
        total_points=total_points,
        total_distance_km=round(total_distance_km, 1),
        total_duration=duration_str,
        dates_json=json.dumps(dates_list, ensure_ascii=False),
        num_dates=len(dates_list),
    )

    out_path.write_text(html, encoding="utf-8")
    logger.info("Carte GPS générée → %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

_R_KM = 6371.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 2 * _R_KM * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _auto_zoom(lats: list[float], lons: list[float]) -> int:
    """Estimate a reasonable Leaflet zoom level."""
    lat_range = max(lats) - min(lats)
    lon_range = max(lons) - min(lons)
    span = max(lat_range, lon_range)
    if span < 0.005:
        return 16
    elif span < 0.02:
        return 15
    elif span < 0.05:
        return 14
    elif span < 0.1:
        return 13
    elif span < 0.3:
        return 12
    elif span < 0.6:
        return 11
    elif span < 1.5:
        return 10
    elif span < 3.0:
        return 9
    elif span < 6.0:
        return 8
    else:
        return 7


# ---------------------------------------------------------------------------
# HTML Template
# ---------------------------------------------------------------------------

_MAP_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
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
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
        background: var(--bg);
        color: var(--text);
        height: 100vh;
        display: flex;
        flex-direction: column;
    }}
    .top-bar {{
        background: var(--surface);
        border-bottom: 1px solid var(--border);
        padding: 0.8rem 1.5rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        z-index: 1000;
    }}
    .top-bar h1 {{
        font-size: 1.2rem;
        white-space: nowrap;
    }}
    .top-bar .stats {{
        display: flex;
        gap: 1.2rem;
        flex-wrap: wrap;
    }}
    .top-bar .stat-item {{
        display: flex;
        flex-direction: column;
        align-items: center;
    }}
    .top-bar .stat-value {{
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--accent);
    }}
    .top-bar .stat-label {{
        font-size: 0.65rem;
        color: var(--text-dim);
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .main-area {{
        flex: 1;
        display: flex;
        overflow: hidden;
    }}
    .sidebar {{
        width: 340px;
        min-width: 280px;
        background: var(--surface);
        border-right: 1px solid var(--border);
        display: flex;
        flex-direction: column;
        overflow: hidden;
    }}
    .sidebar-controls {{
        padding: 0.8rem;
        border-bottom: 1px solid var(--border);
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
    }}
    .sidebar-controls select,
    .sidebar-controls input {{
        width: 100%;
        padding: 0.4rem 0.6rem;
        background: var(--surface2);
        border: 1px solid var(--border);
        color: var(--text);
        border-radius: 6px;
        font-size: 0.85rem;
    }}
    .sidebar-controls select:focus,
    .sidebar-controls input:focus {{
        outline: none;
        border-color: var(--accent);
    }}
    .trace-list {{
        flex: 1;
        overflow-y: auto;
        padding: 0.5rem;
    }}
    .trace-item {{
        background: var(--surface2);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 0.7rem;
        margin-bottom: 0.5rem;
        cursor: pointer;
        transition: border-color 0.15s;
    }}
    .trace-item:hover,
    .trace-item.active {{
        border-color: var(--accent);
    }}
    .trace-item .trace-date {{
        font-size: 0.8rem;
        color: var(--accent);
        font-weight: 600;
    }}
    .trace-item .trace-file {{
        font-family: monospace;
        font-size: 0.7rem;
        color: var(--text-dim);
        word-break: break-all;
    }}
    .trace-item .trace-stats {{
        display: flex;
        gap: 0.8rem;
        margin-top: 0.3rem;
        font-size: 0.75rem;
    }}
    .trace-item .trace-stats span {{
        color: var(--text-dim);
    }}
    .trace-item .trace-stats strong {{
        color: var(--text);
    }}
    .map-container {{
        flex: 1;
        position: relative;
    }}
    #map {{
        width: 100%;
        height: 100%;
    }}
    .legend {{
        position: absolute;
        bottom: 30px;
        right: 10px;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 0.8rem;
        z-index: 1000;
        font-size: 0.75rem;
    }}
    .legend h4 {{
        margin-bottom: 0.4rem;
        font-size: 0.8rem;
    }}
    .legend-gradient {{
        width: 120px;
        height: 14px;
        background: linear-gradient(to right, #00ff00, #ffff00, #ff0000);
        border-radius: 3px;
        margin-bottom: 0.3rem;
    }}
    .legend-labels {{
        display: flex;
        justify-content: space-between;
        color: var(--text-dim);
        font-size: 0.65rem;
    }}
    .toggle-sidebar {{
        position: absolute;
        top: 10px;
        left: 10px;
        z-index: 1001;
        background: var(--surface);
        border: 1px solid var(--border);
        color: var(--text);
        padding: 0.4rem 0.7rem;
        border-radius: 6px;
        cursor: pointer;
        font-size: 0.85rem;
        display: none;
    }}
    .btn-fit {{
        position: absolute;
        top: 10px;
        right: 10px;
        z-index: 1001;
        background: var(--surface);
        border: 1px solid var(--border);
        color: var(--text);
        padding: 0.4rem 0.7rem;
        border-radius: 6px;
        cursor: pointer;
        font-size: 0.8rem;
    }}
    .btn-fit:hover {{
        border-color: var(--accent);
    }}
    .color-mode {{
        display: flex;
        gap: 0.4rem;
    }}
    .color-mode button {{
        flex: 1;
        padding: 0.35rem;
        background: var(--surface2);
        border: 1px solid var(--border);
        color: var(--text-dim);
        border-radius: 5px;
        font-size: 0.75rem;
        cursor: pointer;
    }}
    .color-mode button.active {{
        border-color: var(--accent);
        color: var(--accent);
    }}
    @media (max-width: 768px) {{
        .sidebar {{ display: none; position: absolute; z-index: 1001; height: 100%; }}
        .sidebar.open {{ display: flex; }}
        .toggle-sidebar {{ display: block; }}
    }}
</style>
</head>
<body>

<div class="top-bar">
    <h1>🗺️ {title}</h1>
    <div class="stats">
        <div class="stat-item">
            <div class="stat-value">{total_traces}</div>
            <div class="stat-label">Trajets</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{total_distance_km} km</div>
            <div class="stat-label">Distance</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{total_duration}</div>
            <div class="stat-label">Durée</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{global_max_speed} km/h</div>
            <div class="stat-label">Vitesse max</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{total_points}</div>
            <div class="stat-label">Points GPS</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{num_dates}</div>
            <div class="stat-label">Jours</div>
        </div>
    </div>
</div>

<div class="main-area">
    <button class="toggle-sidebar" id="toggleSidebar">☰ Trajets</button>

    <div class="sidebar" id="sidebar">
        <div class="sidebar-controls">
            <select id="dateFilter">
                <option value="">Toutes les dates</option>
            </select>
            <input type="text" id="searchBox" placeholder="🔍 Rechercher un fichier…">
            <div class="color-mode">
                <button id="modeSpeed" class="active" onclick="setColorMode('speed')">Vitesse</button>
                <button id="modeDate" onclick="setColorMode('date')">Par date</button>
                <button id="modeSimple" onclick="setColorMode('simple')">Uniforme</button>
            </div>
        </div>
        <div class="trace-list" id="traceList"></div>
    </div>

    <div class="map-container">
        <div id="map"></div>
        <button class="btn-fit" id="btnFit" title="Zoom sur tous les trajets">⛶ Vue globale</button>
        <div class="legend" id="legend">
            <h4>Vitesse</h4>
            <div class="legend-gradient"></div>
            <div class="legend-labels">
                <span>0 km/h</span>
                <span>{global_max_speed} km/h</span>
            </div>
        </div>
    </div>
</div>

<script>
// Data
const TRACES = {traces_json};
const DATES = {dates_json};
const MAX_SPEED = {global_max_speed};

// State
let map, traceLayerGroup, globalBounds;
let colorMode = 'speed';
let selectedTrace = null;
let drawnTraces = [];

// Date palette for "by date" mode
const DATE_COLORS = [
    '#58a6ff', '#3fb950', '#f85149', '#d29922', '#bc8cff',
    '#f778ba', '#79c0ff', '#56d364', '#ff7b72', '#e3b341',
    '#d2a8ff', '#ff9bce', '#39d353', '#a5d6ff', '#ffa657'
];

function dateColor(dateStr) {{
    const idx = DATES.indexOf(dateStr);
    return DATE_COLORS[idx % DATE_COLORS.length];
}}

function speedToColor(speed) {{
    const ratio = Math.min(speed / Math.max(MAX_SPEED, 1), 1.0);
    let r, g;
    if (ratio < 0.5) {{
        r = Math.round(255 * ratio * 2);
        g = 255;
    }} else {{
        r = 255;
        g = Math.round(255 * (1 - (ratio - 0.5) * 2));
    }}
    return `rgb(${{r}},${{g}},0)`;
}}

// Init map
function initMap() {{
    map = L.map('map', {{
        zoomControl: true,
        attributionControl: true
    }}).setView([{center_lat}, {center_lon}], {zoom});

    // Dark tile layer
    L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OSM</a> &copy; <a href="https://carto.com/">CARTO</a>',
        subdomains: 'abcd',
        maxZoom: 19
    }}).addTo(map);

    traceLayerGroup = L.layerGroup().addTo(map);

    // Populate sidebar
    populateDates();
    renderTraces();
    drawAllTraces();

    // Compute global bounds
    if (TRACES.length > 0) {{
        const allLats = TRACES.flatMap(t => t.lats);
        const allLons = TRACES.flatMap(t => t.lons);
        if (allLats.length > 0) {{
            globalBounds = L.latLngBounds(
                [Math.min(...allLats), Math.min(...allLons)],
                [Math.max(...allLats), Math.max(...allLons)]
            );
            map.fitBounds(globalBounds, {{ padding: [30, 30] }});
        }}
    }}

    // Event listeners
    document.getElementById('btnFit').addEventListener('click', () => {{
        if (globalBounds) map.fitBounds(globalBounds, {{ padding: [30, 30] }});
    }});
    document.getElementById('dateFilter').addEventListener('change', () => {{
        renderTraces();
        drawAllTraces();
    }});
    document.getElementById('searchBox').addEventListener('input', () => {{
        renderTraces();
        drawAllTraces();
    }});
    document.getElementById('toggleSidebar').addEventListener('click', () => {{
        document.getElementById('sidebar').classList.toggle('open');
    }});
}}

function populateDates() {{
    const sel = document.getElementById('dateFilter');
    DATES.forEach(d => {{
        const opt = document.createElement('option');
        opt.value = d;
        opt.textContent = d;
        sel.appendChild(opt);
    }});
}}

function getFilteredTraces() {{
    const dateVal = document.getElementById('dateFilter').value;
    const search = document.getElementById('searchBox').value.toLowerCase();
    return TRACES.filter(t => {{
        if (dateVal && t.date !== dateVal) return false;
        if (search && !t.filename.toLowerCase().includes(search) && !t.date.includes(search)) return false;
        return true;
    }});
}}

function renderTraces() {{
    const list = document.getElementById('traceList');
    const filtered = getFilteredTraces();
    list.innerHTML = '';
    filtered.forEach((t, i) => {{
        const div = document.createElement('div');
        div.className = 'trace-item' + (selectedTrace === t.stem ? ' active' : '');
        div.innerHTML = `
            <div class="trace-date">${{t.date}}  ${{t.start_time.split('T')[1]?.slice(0,8) || ''}}</div>
            <div class="trace-file">${{t.filename}}</div>
            <div class="trace-stats">
                <span>🚗 <strong>${{t.max_speed_kmh}}</strong> km/h</span>
                <span>⏱ <strong>${{t.duration_s}}</strong>s</span>
                <span>📍 <strong>${{t.points}}</strong> pts</span>
            </div>
        `;
        div.addEventListener('click', () => {{
            selectedTrace = (selectedTrace === t.stem) ? null : t.stem;
            renderTraces();
            if (selectedTrace) {{
                zoomToTrace(t);
            }} else {{
                drawAllTraces();
                if (globalBounds) map.fitBounds(globalBounds, {{ padding: [30, 30] }});
            }}
        }});
        list.appendChild(div);
    }});
}}

function drawTrace(t, highlight) {{
    const lats = t.lats;
    const lons = t.lons;
    const speeds = t.speeds;
    const layers = [];

    if (lats.length < 2) return layers;

    if (colorMode === 'speed') {{
        // Draw segments coloured by speed
        for (let i = 0; i < lats.length - 1; i++) {{
            const avgSpeed = (speeds[i] + speeds[i + 1]) / 2;
            const line = L.polyline(
                [[lats[i], lons[i]], [lats[i + 1], lons[i + 1]]],
                {{
                    color: speedToColor(avgSpeed),
                    weight: highlight ? 5 : 3,
                    opacity: highlight ? 1 : 0.7
                }}
            );
            line.bindPopup(`<b>${{t.filename}}</b><br>${{t.date}}<br>Vitesse: ${{avgSpeed.toFixed(1)}} km/h`);
            layers.push(line);
        }}
    }} else {{
        const color = colorMode === 'date' ? dateColor(t.date) : '#58a6ff';
        const coords = lats.map((lat, i) => [lat, lons[i]]);
        const line = L.polyline(coords, {{
            color: color,
            weight: highlight ? 5 : 3,
            opacity: highlight ? 1 : 0.6
        }});
        line.bindPopup(`<b>${{t.filename}}</b><br>${{t.date}}<br>Max: ${{t.max_speed_kmh}} km/h<br>Moy: ${{t.avg_speed_kmh}} km/h<br>Durée: ${{t.duration_s}}s`);
        layers.push(line);
    }}

    // Start/end markers
    if (highlight) {{
        const startMarker = L.circleMarker([lats[0], lons[0]], {{
            radius: 7, color: '#3fb950', fillColor: '#3fb950', fillOpacity: 1, weight: 2
        }}).bindPopup(`<b>Départ</b><br>${{t.filename}}<br>${{t.start_time}}`);
        const endMarker = L.circleMarker([lats[lats.length-1], lons[lons.length-1]], {{
            radius: 7, color: '#f85149', fillColor: '#f85149', fillOpacity: 1, weight: 2
        }}).bindPopup(`<b>Arrivée</b><br>${{t.filename}}<br>${{t.end_time}}`);
        layers.push(startMarker, endMarker);
    }}

    return layers;
}}

function drawAllTraces() {{
    traceLayerGroup.clearLayers();
    const filtered = getFilteredTraces();
    filtered.forEach(t => {{
        const highlight = selectedTrace === t.stem;
        const layers = drawTrace(t, highlight);
        layers.forEach(l => traceLayerGroup.addLayer(l));
    }});
}}

function zoomToTrace(t) {{
    drawAllTraces();
    if (t.lats.length > 0) {{
        const bounds = L.latLngBounds(
            t.lats.map((lat, i) => [lat, t.lons[i]])
        );
        map.fitBounds(bounds, {{ padding: [50, 50] }});
    }}
}}

function setColorMode(mode) {{
    colorMode = mode;
    document.querySelectorAll('.color-mode button').forEach(b => b.classList.remove('active'));
    document.getElementById('mode' + mode.charAt(0).toUpperCase() + mode.slice(1)).classList.add('active');

    // Update legend
    const legend = document.getElementById('legend');
    if (mode === 'speed') {{
        legend.style.display = 'block';
    }} else {{
        legend.style.display = 'none';
    }}

    drawAllTraces();
}}

document.addEventListener('DOMContentLoaded', initMap);
</script>
</body>
</html>"""
