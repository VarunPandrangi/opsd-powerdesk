"""Embed a local, keyboard-operable 3D view of already-computed series."""

import json
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components


def render_depth_chart(series, *, title, vertical, depth):
    """Each series is (x, y, z, color), sharing x/y scales with the other series."""
    rows = []
    for x, y, z, color in series:
        points = np.column_stack((x, y, z)).astype(float)
        rows.append((points[np.isfinite(points).all(axis=1)], color))

    if not any(len(points) for points, _ in rows):
        return

    combined = np.concatenate([points for points, _ in rows])
    minimum = combined.min(axis=0)
    span = combined.max(axis=0) - minimum
    scale = np.array([6, 2.1, 2.7])
    offset = np.array([-3, -1.05, -1.35])
    safe_span = np.where(span == 0, 1, span)
    ribbons = [
        {"points": (((points - minimum) / safe_span) * scale + offset).tolist(), "color": color}
        for points, color in rows if len(points)
    ]
    payload = json.dumps({"title": title, "vertical": vertical, "depth": depth, "ribbons": ribbons},
                         allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("depth_chart.html").read_text(encoding="utf-8")
    components.html(template.replace("__CHART_DATA__", payload), height=346, scrolling=False)
