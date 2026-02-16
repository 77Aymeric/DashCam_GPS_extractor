"""Generate matplotlib (PNG) and Plotly (HTML) plots for speed + g-force."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def save_matplotlib_plot(
    df: pd.DataFrame,
    events: list | None = None,
    out_path: str | Path = "gforce_plot.png",
) -> Path:
    """Create a two-panel matplotlib figure (speed + g-force) and save as PNG.

    Parameters
    ----------
    df : DataFrame
        Must contain ``timestamp``, ``speed_kmh``, ``accel_robust_g``.
    events : list[GForceEvent], optional
        If provided, shade event regions on the plot.
    out_path : str or Path
        Output file path.

    Returns
    -------
    Path
        The path to the saved image.
    """
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    t = df["timestamp"]
    speed = df["speed_kmh"]
    g_col = "accel_robust_g" if "accel_robust_g" in df.columns else "accel_g"
    g = df[g_col]

    # --- Speed panel ---
    ax1.plot(t, speed, color="#2196F3", linewidth=0.8, label="Vitesse")
    ax1.set_ylabel("Vitesse (km/h)")
    ax1.set_title("Vitesse et accélération longitudinale (G-force)")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # --- G-force panel ---
    ax2.plot(t, g, color="#333333", linewidth=0.6, label="G longitudinal")
    ax2.axhline(0, color="gray", linewidth=0.5)
    ax2.set_ylabel("Accélération (g)")
    ax2.set_xlabel("Temps")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    # Shade events
    if events:
        for ev in events:
            color = "#F44336" if ev.event_type == "braking" else "#4CAF50"
            alpha = min(0.4, 0.15 + 0.3 * abs(ev.peak_g))
            for ax in (ax1, ax2):
                ax.axvspan(ev.start_time, ev.end_time, alpha=alpha, color=color, zorder=0)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    logger.info("Matplotlib plot saved to %s", out_path)
    return out_path


def save_plotly_chart(
    df: pd.DataFrame,
    events: list | None = None,
    out_path: str | Path = "gforce_interactive.html",
) -> Path:
    """Create an interactive Plotly chart and save as standalone HTML.

    Parameters
    ----------
    df : DataFrame
        Must contain ``timestamp``, ``speed_kmh``, ``accel_robust_g``.
    events : list[GForceEvent], optional
        Displayed as shaded regions.
    out_path : str or Path
        Output file path.

    Returns
    -------
    Path
        The path to the saved HTML file.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    g_col = "accel_robust_g" if "accel_robust_g" in df.columns else "accel_g"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Vitesse (km/h)", "G-force longitudinal"),
    )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["speed_kmh"],
            mode="lines",
            name="Vitesse",
            line=dict(color="#2196F3", width=1),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df[g_col],
            mode="lines",
            name="G longitudinal",
            line=dict(color="#333333", width=1),
        ),
        row=2,
        col=1,
    )

    # Add event shapes
    if events:
        for ev in events:
            color = "rgba(244,67,54,0.2)" if ev.event_type == "braking" else "rgba(76,175,80,0.2)"
            for row in (1, 2):
                fig.add_vrect(
                    x0=ev.start_time,
                    x1=ev.end_time,
                    fillcolor=color,
                    layer="below",
                    line_width=0,
                    row=row,
                    col=1,
                )

    fig.update_yaxes(title_text="km/h", row=1, col=1)
    fig.update_yaxes(title_text="g", row=2, col=1)
    fig.update_xaxes(title_text="Temps", row=2, col=1)

    fig.update_layout(
        title="GPS G-Force Analysis",
        height=650,
        template="plotly_white",
        hovermode="x unified",
    )

    fig.write_html(str(out_path), include_plotlyjs="cdn")
    logger.info("Plotly chart saved to %s", out_path)
    return out_path
