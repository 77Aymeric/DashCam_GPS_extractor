# DashCam GPS Extractor

**Extract GPS data from dashcam videos and approximate longitudinal G-forces (acceleration / braking).**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## The Problem

Modern dashcams embed GPS data (speed, coordinates, timestamps) directly inside their MP4 video files using proprietary binary formats. This valuable data is **locked away** — most software can't read it, and there's no easy way to:

- **Visualize your driving behavior** (speed profiles, acceleration patterns)
- **Detect hard braking or acceleration events** for safety analysis
- **See all your trips on a map** with speed-coloured traces
- **Export the GPS data** to open formats (CSV, JSON) for further analysis
- **Process hundreds of clips** from a road trip in batch

## The Solution

**DashCam GPS Extractor** reads the raw binary GPS stream embedded in dashcam video files (Viofo A129 / Novatek chipset), extracts speed and position data, and computes **longitudinal G-forces** using numerical differentiation (dv/dt).

It provides:

- **CLI tool** — analyze a single file or an entire folder in one command
- **Batch processing** — process hundreds of clips and generate a browsable manifest
- **Interactive GPS map** — visualize all your trips on a Leaflet map with speed-coloured traces
- **Web dashboard** — interactive dashboard to browse, filter, and sort all analyzed clips
- **Upload interface** — drag-and-drop web UI to analyze files on the fly
- **Multiple export formats** — CSV, JSON, PNG charts, interactive HTML (Plotly)
- **GPX & CSV import** — also works with standard GPS formats, not just dashcam MP4s

---

## Example Output

### Speed & G-Force Analysis

![G-Force Analysis Example](docs/images/example_analysis.png)

*Speed profile (top) and longitudinal G-force (bottom) extracted from GPS data. Green bars = acceleration, red bars = braking. Orange dashed lines show the event detection threshold (±0.25g).*

### Data Distributions

![Data Distributions](docs/images/example_distributions.png)

*Speed and G-force distributions from a driving session. Most driving happens under ±0.1g — hard events are rare but clearly visible.*

### Demo Plot (Synthetic Data)

![Demo Output](docs/images/demo_gforce_plot.png)

*Output from `gpsgforce demo` — synthetic 10-minute drive with acceleration, cruising, braking, and stopping phases.*

### Terminal Report

```
───────────────────────────── GPS G-Force — Résumé ─────────────────────────────

  Durée totale               178 s (3.0 min)
  Échantillons               179
  Fréquence moyenne          1.00 Hz
  Max freinage               -0.273 g  (-2.68 m/s²)
  Max accélération           0.250 g  (2.45 m/s²)
  95e percentile |g|         0.146 g
  Événements freinage        1
  Événements accélération    0

✓ Analyse terminée !
```

---

## Important Limitations

> **This is an approximation, not a precision measurement.**

| Limitation | Impact |
|---|---|
| GPS at 1 Hz | Very brief accelerations (< 1 s) are underestimated or invisible |
| Internal GPS filtering | The GPS receiver already smooths speed, dampening peaks |
| No accelerometer | Only **longitudinal** acceleration (forward/backward) is estimated via dv/dt |
| dv/dt approximation | Finite differences amplify noise — smoothing is necessary |
| No lateral G | Without reliable heading data per turn, lateral G is not calculated |

**In practice**: G values are **underestimated by 20–40%** compared to a real accelerometer, and very short events are missed. Use this tool for **qualitative** and comparative analysis, not absolute measurements.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/77Aymeric/DashCam_GPS_extractor.git
cd DashCam_GPS_extractor

# Create a virtual environment (recommended)
python3.11 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install in editable mode
pip install -e .

# With scipy (for Savitzky-Golay filter — recommended)
pip install -e ".[scipy]"

# For development (adds pytest)
pip install -e ".[dev]"
```

## Quick Start

### 1. Analyze a dashcam MP4

```bash
# Single file
gpsgforce analyze dashcam_clip.MP4

# Entire folder (merges clips chronologically)
gpsgforce analyze /path/to/dashcam/clips/ --out ./results

# With advanced options
gpsgforce analyze /path/to/clips/ \
    --smooth sgolay \
    --window 7 \
    --event-threshold-g 0.20 \
    --min-event-seconds 1.5 \
    --interactive \
    --export-json \
    --out ./results
```

### 2. Try with synthetic demo data

```bash
gpsgforce demo --out ./demo_output
```

### 3. Batch process + Dashboard

```bash
# Process all MP4 files in a folder
gpsgforce batch /path/to/dashcam/clips/ --out ./gforce_results

# Launch the interactive dashboard
gpsgforce dashboard ./gforce_results --port 8001
# Open http://127.0.0.1:8001 — browse all clips
# Open http://127.0.0.1:8001/map — interactive GPS map of all trips
```

### 4. Generate an interactive GPS map

```bash
# From a folder of MP4 files (extracts GPS directly)
gpsgforce map /path/to/dashcam/clips/

# From existing batch results
gpsgforce map ./gforce_results/

# Custom output path
gpsgforce map /path/to/clips/ -o my_trips_map.html
```

The generated map features:
- **Speed-coloured traces** (green → yellow → red)
- **Sidebar** with all trips, searchable and filterable by date
- **Click on a trip** to zoom in with start/end markers
- **Three display modes**: by speed, by date, or uniform colour

### 5. Web upload interface

```bash
gpsgforce serve --port 8000
# Open http://127.0.0.1:8000 — drag & drop your files
# GPS map is automatically generated and shown in the results
```

### 6. Analyze GPX or CSV files

```bash
gpsgforce analyze trace.gpx --out ./out
gpsgforce analyze data.csv --format csv --out ./out
```

---

## CLI Options

| Option | Default | Description |
|---|---|---|
| `--out` | `./out` | Output folder |
| `--resample-hz` | `1.0` | Resampling frequency (Hz) |
| `--smooth` | `median` | Smoothing method: `none`, `median`, `sgolay`, `ema` |
| `--window` | `5` | Smoothing window size |
| `--event-threshold-g` | `0.25` | G threshold for event detection |
| `--min-event-seconds` | `2.0` | Minimum event duration (seconds) |
| `--max-speed-jump-mps` | `25.0` | Max speed jump before rejection (m/s) |
| `--plot/--no-plot` | `--plot` | Generate PNG chart |
| `--interactive` | off | Generate interactive Plotly chart (HTML) |
| `--export-json` | off | Export events as JSON |
| `--format` | `auto` | Input format: `auto`, `mp4`, `gpx`, `csv` |

---

## Output Files

| File | Description |
|---|---|
| `gforce_data.csv` | Time series: timestamp, speed, acceleration (m/s² and g), confidence |
| `gforce_plot.png` | Speed + G-force chart (matplotlib) |
| `gforce_interactive.html` | Zoomable interactive chart (Plotly) |
| `events.json` | Detected events in JSON format |
| `gps_map.html` | Interactive Leaflet map with all GPS traces (batch & map commands) |
| `gps_trace.json` | Per-clip GPS coordinates (generated by batch for the map) |

### Expected CSV Input Format

```csv
timestamp,speed_kmh
2026-01-18T15:14:20Z,52.3
2026-01-18T15:14:21Z,53.1
```

Optional columns: `lat`, `lon`, `speed_mps` (instead of `speed_kmh`).
Timestamps can be ISO 8601 or Unix (seconds).

---

## Supported Dashcams

Currently tested with:

- **Viofo A129** (Novatek chipset) — primary target
- Any dashcam using the **Novatek GPS binary format**

Other dashcams may work if they embed GPS in a similar binary format. GPX and CSV import provide universal compatibility.

### Exporting GPX from Dashcam Viewer

If you prefer to use a GPX file rather than direct MP4 extraction:

1. Open the video in **Dashcam Viewer** (or similar software)
2. **File → Export GPS Data → GPX format**
3. Save the `.gpx` file
4. `gpsgforce analyze trace.gpx`

---

## Architecture

```
gpsgforce/
├── cli.py           # Typer CLI entrypoint (6 commands)
├── io_mp4.py        # Binary GPS extraction from Novatek/Viofo MP4
├── io_gpx.py        # GPX import (via gpxpy)
├── io_csv.py        # CSV import
├── preprocess.py    # Cleaning, resampling, smoothing (median/sgolay/EMA)
├── accel.py         # dv/dt computation, conversion to g
├── events.py        # Event detection (braking/acceleration)
├── plots.py         # matplotlib + Plotly charts
├── report.py        # Terminal report (rich) + CSV/JSON export
├── sample.py        # Synthetic data generator
├── batch.py         # Batch processing + manifest generation + GPS traces
├── gps_map.py       # Interactive Leaflet GPS map generator
├── dashboard.py     # FastAPI dashboard for browsing clips + GPS map
└── web/
    ├── app.py           # FastAPI upload interface + GPS map integration
    └── templates/
        └── index.html   # Upload UI template
```

---

## How It Works

1. **GPS Extraction** — The tool reads the binary GPS stream embedded in MP4 files by the Novatek chipset. It parses frames containing timestamp, latitude, longitude, and speed.

2. **Preprocessing** — Raw GPS data is cleaned (spike removal), resampled to a uniform frequency, and smoothed using configurable filters (median, Savitzky-Golay, or EMA).

3. **Acceleration Computation** — Longitudinal acceleration is computed using central finite differences on the speed signal: `a = dv/dt`, then converted to g-force units (`g = a / 9.81`).

4. **Event Detection** — Periods where |g| exceeds a configurable threshold for a minimum duration are flagged as braking or acceleration events.

5. **GPS Mapping** — All extracted GPS coordinates are plotted on an interactive Leaflet map. Traces are coloured by speed (green→yellow→red), with a sidebar for navigation, date filtering, and trip selection.

6. **Output** — Results are exported as CSV data, PNG/HTML charts, JSON events, interactive GPS map, and terminal summary.

---

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run a specific test
pytest tests/test_accel.py -v
```

---

## License

[MIT](LICENSE)
