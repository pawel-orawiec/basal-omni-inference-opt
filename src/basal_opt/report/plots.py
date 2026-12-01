"""Gate B5 summary plots: self-contained SVG with light and dark colours (no plotting library)."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

STYLE = """<style>
svg { --surface: #ffffff; --text: #191919; --muted: #666666; --grid: #e6e6e6;
  --series-1: #257de0; --series-2: #f47230; }
@media (prefers-color-scheme: dark) { svg { --surface: #191919; --text: #efefef;
  --muted: #9c9c9c; --grid: #333333; --series-1: #338ced; --series-2: #e76624; } }
text { font: 12px system-ui, sans-serif; fill: var(--text); }
.muted { fill: var(--muted); } .title { font-weight: 600; font-size: 13px; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--muted); stroke-width: 1; }
.link { stroke: var(--muted); stroke-width: 2; }
</style>"""
LABEL_W = 330
PLOT_W = 360
ROW_H = 22


class Svg:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img"><title>{escape(title)}</title>',
            STYLE,
            f'<rect width="{width}" height="{height}" fill="var(--surface)"/>',
        ]

    def add(self, element: str) -> None:
        self.parts.append(element)

    def text(self, x: float, y: float, value: str, cls: str = "", anchor: str = "start") -> None:
        attr = f' class="{cls}"' if cls else ""
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{attr}>{escape(value)}</text>'
        )

    def render(self) -> str:
        return "\n".join([*self.parts, "</svg>"]) + "\n"


def _axis(svg: Svg, x0: float, y0: float, height: float, top: float, step: float) -> None:
    ticks = int(round(top / step))
    for i in range(ticks + 1):
        value = i * step
        x = x0 + value / top * PLOT_W
        svg.add(f'<line class="grid" x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + height}"/>')
        svg.text(x, y0 + height + 14, f"{value:g}", "muted", "middle")
    svg.add(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + height}"/>')


def throughput_svg(summary: dict[str, Any]) -> str:
    """Decisions/s per configuration, one panel per timing method group and load point."""
    panels: list[tuple[str, list[tuple[str, float, str]]]] = []
    server = [c for c in summary["configurations"] if c["axis"] == "concurrency"]
    for load in (1, 8, 32):
        rows = []
        for c in server:
            point = next(p for p in c["points"] if p["concurrency"] == load)
            t = point["timing"]
            tip = (
                f"{c['label']}, C = {load}: {t['decisions_per_second']:.2f} decisions/s, "
                f"p50 {t['p50_ms']:.1f} ms ({c['timing_method']})"
            )
            rows.append((c["label"], float(t["decisions_per_second"]), tip))
        panels.append((f"RTX 3090 server, HTTP, C = {load}", rows))
    for c in (c for c in summary["configurations"] if c["axis"] == "batch"):
        rows = []
        for point in c["points"]:
            t = point["timing"]
            tip = (
                f"{c['label']}, B = {point['batch']}: {t['decisions_per_second']:.2f} "
                f"decisions/s, p50 {t['p50_ms']:.1f} ms per request (direct runtime call, 40W)"
            )
            rows.append((f"B = {point['batch']}", float(t["decisions_per_second"]), tip))
        panels.append((f"{c['label']}, 40W, direct runtime call", rows))
    top = 12.0
    height = 40 + sum(30 + len(rows) * ROW_H + 26 for _, rows in panels)
    svg = Svg(LABEL_W + PLOT_W + 60, height, "Decisions per second by configuration")
    svg.text(10, 20, "Decisions per second (higher is better)", "title")
    svg.text(
        10,
        36,
        "Server and Jetson rows are timed differently and are not compared by ratio.",
        "muted",
    )
    y = 56.0
    for title, rows in panels:
        svg.text(10, y + 12, title, "title")
        y0 = y + 22
        x0 = LABEL_W
        _axis(svg, x0, y0, len(rows) * ROW_H, top, 2.0)
        for i, (label, value, tip) in enumerate(rows):
            cy = y0 + i * ROW_H
            svg.text(x0 - 8, cy + 15, label, "", "end")
            width = max(value / top * PLOT_W, 1.0)
            svg.add(
                f'<rect x="{x0 + 1}" y="{cy + 4}" width="{width:.1f}" height="{ROW_H - 8}" '
                f'rx="2" fill="var(--series-1)"><title>{escape(tip)}</title></rect>'
            )
            svg.text(x0 + width + 6, cy + 15, f"{value:.2f}", "muted")
        y = y0 + len(rows) * ROW_H + 26
    return svg.render()


def calibration_svg(summary: dict[str, Any]) -> str:
    """Uniform ECE on val_eval per configuration: stock calibration and cal_fit refit."""
    configs = summary["configurations"]
    top = 0.10
    plot_h = len(configs) * ROW_H
    svg = Svg(LABEL_W + PLOT_W + 60, 100 + plot_h, "Calibration error by configuration")
    svg.text(10, 20, "Uniform ECE on val_eval, 800 decisions (lower is better)", "title")
    legend = [("var(--series-1)", "stock CALIBRATION.json"), ("var(--series-2)", "cal_fit refit")]
    lx = 10.0
    for colour, name in legend:
        svg.add(f'<circle cx="{lx + 5}" cy="36" r="5" fill="{colour}"/>')
        svg.text(lx + 14, 40, name)
        lx += 190
    x0, y0 = float(LABEL_W), 56.0
    _axis(svg, x0, y0, plot_h, top, 0.02)
    for i, c in enumerate(configs):
        cy = y0 + i * ROW_H + ROW_H / 2
        svg.text(x0 - 8, cy + 4, c["label"], "", "end")
        stock = c["quality"]["stock"]["ece_uniform"]
        refit = c["quality"]["refit"]["ece_uniform"] if c["quality"]["refit"] else None
        xs = x0 + stock / top * PLOT_W
        if refit is not None:
            xr = x0 + refit / top * PLOT_W
            svg.add(f'<line class="link" x1="{xs:.1f}" y1="{cy}" x2="{xr:.1f}" y2="{cy}"/>')
            svg.add(
                f'<circle cx="{xr:.1f}" cy="{cy}" r="5" fill="var(--series-2)" '
                f'stroke="var(--surface)" stroke-width="2"><title>{escape(c["label"])}: refit '
                f"ECE {refit:.4f}</title></circle>"
            )
        else:
            svg.text(xs + 12, cy + 4, "refit not measured", "muted")
        svg.add(
            f'<circle cx="{xs:.1f}" cy="{cy}" r="5" fill="var(--series-1)" '
            f'stroke="var(--surface)" stroke-width="2"><title>{escape(c["label"])}: stock '
            f"ECE {stock:.4f}</title></circle>"
        )
    return svg.render()


def write_plots(summary: dict[str, Any], folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, text in (
        ("throughput.svg", throughput_svg(summary)),
        ("calibration.svg", calibration_svg(summary)),
    ):
        path = folder / name
        path.write_text(text)
        out.append(path)
    return out
