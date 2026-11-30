"""Inline SVG charts (no plotting dependency, works offline in email/HTML)."""

from __future__ import annotations

import math
from typing import Any, Sequence

from drift_alert.formatting import fmt_num

ACCENT = "#0f766e"
ACCENT_2 = "#b45309"
GREY = "#cbd5e1"
INK = "#0f172a"
MUTED = "#64748b"


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def hist_overlay_svg(
    hist: dict[str, Any] | None,
    *,
    width: int = 420,
    height: int = 130,
    accent: str = ACCENT,
    label_left: str | None = None,
    label_right: str | None = None,
) -> str:
    """Overlaid reference (grey) vs live (accent) histogram."""
    if not hist:
        return ""
    edges = [float(e) for e in hist.get("edges", [])]
    ref = [float(c) for c in hist.get("ref_counts", [])]
    live = [float(c) for c in hist.get("live_counts", [])]
    if len(edges) < 2 or not ref:
        return ""
    n_ref, n_live = sum(ref) or 1.0, sum(live) or 1.0
    ref_rates = [c / n_ref for c in ref]
    live_rates = [c / n_live for c in live] if len(live) == len(ref) else [0.0] * len(ref)
    peak = max(max(ref_rates), max(live_rates), 1e-9)
    pad_l, pad_r, pad_t, pad_b = 6, 6, 8, 22
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    bar_w = plot_w / len(ref_rates)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" '
        f'aria-label="Reference versus live distribution" xmlns="http://www.w3.org/2000/svg">'
    ]
    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" rx="4"/>'
    )
    for i, rate in enumerate(ref_rates):
        h = plot_h * rate / peak
        x = pad_l + i * bar_w
        parts.append(
            f'<rect x="{x + 0.6:.2f}" y="{pad_t + plot_h - h:.2f}" width="{bar_w - 1.2:.2f}" '
            f'height="{h:.2f}" fill="{GREY}" opacity="0.85"/>'
        )
    for i, rate in enumerate(live_rates):
        h = plot_h * rate / peak
        x = pad_l + i * bar_w
        parts.append(
            f'<rect x="{x + bar_w * 0.18:.2f}" y="{pad_t + plot_h - h:.2f}" '
            f'width="{bar_w * 0.64:.2f}" height="{h:.2f}" fill="{accent}" opacity="0.85" rx="1.5"/>'
        )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" '
        f'stroke="#94a3b8" stroke-width="1"/>'
    )
    left = label_left if label_left is not None else fmt_num(edges[0], 2)
    right = label_right if label_right is not None else fmt_num(edges[-1], 2)
    parts.append(
        f'<text x="{pad_l}" y="{height - 6}" font-size="10" fill="{MUTED}">{_esc(left)}</text>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w}" y="{height - 6}" font-size="10" fill="{MUTED}" '
        f'text-anchor="end">{_esc(right)}</text>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w / 2}" y="{height - 6}" font-size="10" fill="{MUTED}" '
        f'text-anchor="middle">reference (grey) / live (colour)</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def hbar_svg(
    items: Sequence[dict[str, Any]],
    *,
    width: int = 420,
    height: int | None = None,
    value_key: str = "importance",
    label_key: str = "feature",
    accent: str = ACCENT,
) -> str:
    if not items:
        return ""
    row_h = 22
    height = height or (len(items) * row_h + 10)
    label_w = 150
    plot_w = width - label_w - 60
    peak = max([float(i.get(value_key, 0) or 0) for i in items] + [1e-9])
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" '
        f'aria-label="Feature importance ranking" xmlns="http://www.w3.org/2000/svg">'
    ]
    for idx, item in enumerate(items):
        y = 6 + idx * row_h
        value = float(item.get(value_key, 0) or 0)
        bar_w = max(1.0, plot_w * value / peak)
        label = str(item.get(label_key, ""))
        if len(label) > 22:
            label = label[:20] + "…"
        parts.append(
            f'<text x="0" y="{y + 13}" font-size="11" fill="{INK}">{_esc(label)}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y + 4}" width="{bar_w:.2f}" height="10" rx="3" fill="{accent}"/>'
        )
        parts.append(
            f'<text x="{label_w + bar_w + 6:.2f}" y="{y + 13}" font-size="10" fill="{MUTED}">'
            f'{_esc(fmt_num(value * 100, 1))}%</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def line_svg(
    points: Sequence[dict[str, Any]],
    *,
    value_key: str = "prediction_psi",
    width: int = 640,
    height: int = 170,
    threshold: float = 0.25,
    accent: str = ACCENT,
) -> str:
    """Line chart with a dashed threshold line (used for the drift timeline)."""
    usable = [p for p in points if p.get(value_key) is not None]
    if len(usable) < 2:
        return '<p class="muted">Not enough history buckets to draw a trend.</p>'
    values = [float(p[value_key]) for p in usable]
    peak = max(max(values), threshold) * 1.15
    pad_l, pad_r, pad_t, pad_b = 34, 10, 12, 26
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    step = plot_w / max(len(usable) - 1, 1)

    def coords(i: int, value: float) -> tuple[float, float]:
        return pad_l + i * step, pad_t + plot_h - plot_h * value / peak

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" '
        f'aria-label="Drift over time" xmlns="http://www.w3.org/2000/svg">'
    ]
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1 - frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 6}" y="{y + 3:.1f}" font-size="9" fill="{MUTED}" '
            f'text-anchor="end">{fmt_num(peak * frac, 2)}</text>'
        )
    ty = pad_t + plot_h - plot_h * threshold / peak
    parts.append(
        f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{pad_l + plot_w}" y2="{ty:.1f}" '
        f'stroke="{ACCENT_2}" stroke-width="1" stroke-dasharray="4 4"/>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w}" y="{ty - 4:.1f}" font-size="9" fill="{ACCENT_2}" '
        f'text-anchor="end">major threshold {threshold:.2f}</text>'
    )
    path = " ".join(
        ("M" if i == 0 else "L") + f"{coords(i, value)[0]:.1f},{coords(i, value)[1]:.1f}"
        for i, value in enumerate(values)
    )
    parts.append(f'<path d="{path}" fill="none" stroke="{accent}" stroke-width="2"/>')
    for i, (point, value) in enumerate(zip(usable, values)):
        x, y = coords(i, value)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{accent}"/>')
        if i % max(1, len(usable) // 7) == 0 or i == len(usable) - 1:
            parts.append(
                f'<text x="{x:.1f}" y="{height - 8}" font-size="9" fill="{MUTED}" '
                f'text-anchor="middle">{_esc(point.get("label", ""))}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def score_ring_svg(score: float, decision: str, size: int = 108) -> str:
    colours = {"retrain": "#b91c1c", "investigate": "#b45309", "ignore": "#15803d"}
    colour = colours.get(decision, ACCENT)
    radius = size / 2 - 8
    circumference = 2 * math.pi * radius
    filled = circumference * max(0.0, min(100.0, score)) / 100.0
    centre = size / 2
    return (
        f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" '
        f'aria-label="Drift score {score:.0f} out of 100">'
        f'<circle cx="{centre}" cy="{centre}" r="{radius}" fill="none" stroke="#e2e8f0" stroke-width="9"/>'
        f'<circle cx="{centre}" cy="{centre}" r="{radius}" fill="none" stroke="{colour}" '
        f'stroke-width="9" stroke-linecap="round" stroke-dasharray="{filled:.1f} {circumference:.1f}" '
        f'transform="rotate(-90 {centre} {centre})"/>'
        f'<text x="{centre}" y="{centre + 2}" text-anchor="middle" font-size="24" font-weight="700" '
        f'fill="{INK}">{score:.0f}</text>'
        f'<text x="{centre}" y="{centre + 18}" text-anchor="middle" font-size="9" fill="{MUTED}">/ 100</text>'
        f"</svg>"
    )
