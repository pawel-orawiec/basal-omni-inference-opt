"""Gate B3 plots, generated from the recorded scores and calibration files (never hand-edited).

Writes SVG to `artifacts/b3/plots/`:

- `reliability.svg`: E0 BF16 refit, E2 W4A16 stock and E2 W4A16 refit (15 uniform bins);
- `reliability_all.svg`: every row under both schemes;
- `risk_coverage.svg`: selective error against coverage for E0, E2 and E2-ple-int8, stock and refit;
- `score_drift.svg`: per-decision centered option-score differences against E0.

With `--add-row jetson_int4 --plots artifacts/b4/plots` (Gate B4), the Jetson row is drawn beside
the B3 rows in every figure.

Uses the same inputs and checks as `score_b3.py`. CPU only; standard library plus numpy.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from html import escape
from pathlib import Path

import numpy as np
from b3_rows import ARTIFACTS, B3_ROWS, ROWS, scores
from run_bf16 import benchmark_paths, read_split
from score_b3 import REFERENCE, SPLIT, calibrations, decisions

from basal_opt.common.platform import require_platform_architecture
from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.metrics import Decision, quality

PLOTS = ARTIFACTS / "plots"
SHORT = {"jetson_int4": "Jetson W4A16"}  # panel titles and legend entries for added rows
BINS = 15
SERIES = ("var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)")
STYLE = """<style>
svg { --surface: #ffffff; --text: #191919; --muted: #666666; --grid: #e6e6e6;
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600; }
@media (prefers-color-scheme: dark) { svg { --surface: #191919; --text: #efefef;
  --muted: #9c9c9c; --grid: #333333; --series-1: #338ced; --series-2: #e76624;
  --series-3: #00a888; --series-4: #d28e05; } }
text { font: 12px system-ui, sans-serif; fill: var(--text); }
.muted { fill: var(--muted); } .title { font-weight: 600; font-size: 13px; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--muted); stroke-width: 1; }
.ideal { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; fill: none; }
</style>"""


class Canvas:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.width, self.height = width, height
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

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join([*self.parts, "</svg>"]) + "\n")


class Panel:
    """A unit-square plot area with gridlines and 0-1 axes."""

    def __init__(
        self,
        canvas: Canvas,
        x: float,
        y: float,
        size: float,
        title: str,
        xspan: tuple[float, float] = (0.0, 1.0),
        ytop: float = 1.0,
    ) -> None:
        self.canvas, self.x, self.y, self.size = canvas, x, y, size
        low, high = xspan
        canvas.text(x, y - 10, title, "title")
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx, gy = self.px(tick, 0), self.px(0, tick)
            canvas.add(
                f'<line class="grid" x1="{x}" y1="{gy[1]:.1f}" x2="{x + size}" y2="{gy[1]:.1f}"/>'
            )
            canvas.text(x - 6, gy[1] + 4, f"{tick * ytop:g}", "muted", "end")
            label = f"{low + tick * (high - low):g}"
            canvas.text(gx[0], y + size + 16, label, "muted", "middle")
        canvas.add(f'<line class="axis" x1="{x}" y1="{y + size}" x2="{x + size}" y2="{y + size}"/>')

    def px(self, u: float, v: float) -> tuple[float, float]:
        return self.x + u * self.size, self.y + (1 - v) * self.size

    def labels(self, xlabel: str, ylabel: str) -> None:
        self.canvas.text(self.x + self.size / 2, self.y + self.size + 34, xlabel, "muted", "middle")
        cx, cy = self.x - 34, self.y + self.size / 2
        self.canvas.add(
            f'<text x="{cx:.1f}" y="{cy:.1f}" class="muted" text-anchor="middle" '
            f'transform="rotate(-90 {cx:.1f} {cy:.1f})">{escape(ylabel)}</text>'
        )


def confidence_and_correct(rows: Sequence[Decision]) -> tuple[np.ndarray, np.ndarray]:
    probabilities = [np.exp(row.log_probabilities()) for row in rows]
    confidence = np.array([float(np.max(p)) for p in probabilities])
    correct = np.array([int(np.argmax(p)) == row.target for p, row in zip(probabilities, rows)])
    return confidence, correct.astype(float)


def reliability(panel: Panel, rows: Sequence[Decision]) -> None:
    confidence, correct = confidence_and_correct(rows)
    edges = np.linspace(0, 1, BINS + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, BINS - 1)
    width = panel.size / BINS
    panel.canvas.add(
        f'<path class="ideal" d="M{panel.px(0, 0)[0]:.1f},{panel.px(0, 0)[1]:.1f} '
        f'L{panel.px(1, 1)[0]:.1f},{panel.px(1, 1)[1]:.1f}"/>'
    )
    for b in range(BINS):
        members = index == b
        count = int(members.sum())
        if not count:
            continue
        accuracy, mean = float(correct[members].mean()), float(confidence[members].mean())
        left, top = panel.px(edges[b], accuracy)
        bottom = panel.y + panel.size
        panel.canvas.add(
            f'<rect x="{left + 1:.1f}" y="{top:.1f}" width="{width - 2:.1f}" '
            f'height="{max(bottom - top, 0.5):.1f}" rx="2" fill="var(--series-1)">'
            f"<title>confidence {edges[b]:.2f}-{edges[b + 1]:.2f}: {count} decisions, "
            f"accuracy {accuracy:.3f}, mean confidence {mean:.3f}</title></rect>"
        )
        mx, my = panel.px(mean, mean)
        panel.canvas.add(
            f'<line x1="{left + 1:.1f}" x2="{left + width - 1:.1f}" y1="{my:.1f}" y2="{my:.1f}" '
            'stroke="var(--text)" stroke-width="2"/>'
        )
    result = quality(rows)
    panel.canvas.text(
        panel.x + panel.size / 2,
        panel.y + panel.size + 50,
        "bars: accuracy · black tick: mean confidence",
        "muted",
        "middle",
    )
    panel.canvas.text(
        panel.x + 6,
        panel.y + 16,
        f"ECE {result.ece_uniform:.3f} · adaptive {result.ece_adaptive:.3f}",
        "muted",
    )


def risk_coverage(panel: Panel, series: list[tuple[str, Sequence[Decision]]], top: float) -> None:
    for slot, (label, rows) in enumerate(series):
        confidence, correct = confidence_and_correct(rows)
        order = np.argsort(-confidence, kind="stable")
        risk = np.cumsum(1 - correct[order]) / np.arange(1, len(rows) + 1)
        coverage = np.arange(1, len(rows) + 1) / len(rows)
        points = " ".join(
            f"{panel.px(c, min(r / top, 1))[0]:.1f},{panel.px(c, min(r / top, 1))[1]:.1f}"
            for c, r in zip(coverage, risk)
        )
        panel.canvas.add(
            f'<polyline points="{points}" fill="none" stroke="{SERIES[slot]}" stroke-width="2">'
            f"<title>{escape(label)}: error {risk[-1]:.3f} at full coverage</title></polyline>"
        )


def legend(canvas: Canvas, x: float, y: float, labels: Sequence[str]) -> None:
    """One row of swatches; the curves overlap too closely for direct labels."""
    for slot, label in enumerate(labels):
        left = x + 140 * slot
        canvas.add(
            f'<rect x="{left}" y="{y - 10}" width="12" height="12" rx="2" fill="{SERIES[slot]}"/>'
        )
        canvas.text(left + 18, y, label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument(
        "--add-row", action="append", default=[], choices=sorted(set(ROWS) - set(B3_ROWS))
    )
    parser.add_argument("--plots", type=Path, default=PLOTS)
    args = parser.parse_args()
    require_platform_architecture("rtx3090_server")
    names = list(B3_ROWS) + args.add_row
    files = calibrations(args.model, names)
    paths = benchmark_paths(args.data, "v2")
    frozen = json.loads(paths.lock.read_text())["splits"][SPLIT]
    samples = read_split(paths.production, SPLIT, frozen)
    stock = StockCalibration.load(Path(files["stock"]["path"]))
    values = {name: scores(name, SPLIT, samples) for name in names}
    rows: dict[tuple[str, str], list[Decision]] = {}
    for name in names:
        refit = StockCalibration.load(Path(files[name]["path"]), engine=ROWS[name].engine)
        rows[name, "stock"] = decisions(samples, values[name], stock)
        rows[name, "refit"] = decisions(samples, values[name], refit)

    size, gap = 220, 90
    panels = [
        (REFERENCE, "refit", "E0 BF16, refit"),
        ("e2", "stock", "E2 W4A16, stock"),
        ("e2", "refit", "E2 W4A16, refit"),
    ] + [
        (name, scheme, f"{SHORT.get(name, name)}, {scheme}")
        for name in args.add_row
        for scheme in ("stock", "refit")
    ]
    canvas = Canvas(len(panels) * (size + gap) + 40, size + 120, "B3 reliability: BF16 vs W4A16")
    for i, (name, scheme, title) in enumerate(panels):
        panel = Panel(canvas, 70 + i * (size + gap), 40, size, title)
        reliability(panel, rows[name, scheme])
        panel.labels("confidence", "accuracy")
    canvas.save(args.plots / "reliability.svg")

    canvas = Canvas(len(names) * (size + gap) + 40, 2 * (size + 90) + 30, "B3 reliability")
    for i, name in enumerate(names):
        for j, scheme in enumerate(("stock", "refit")):
            panel = Panel(
                canvas,
                70 + i * (size + gap),
                40 + j * (size + 90),
                size,
                f"{SHORT.get(name, ROWS[name].label)}, {scheme}",
            )
            reliability(panel, rows[name, scheme])
            panel.labels("confidence", "accuracy")
    canvas.save(args.plots / "reliability_all.svg")

    top = 0.3
    shown = [(REFERENCE, "E0 BF16"), ("e2", "E2 W4A16"), ("e2-ple-int8", "E2-ple-int8")]
    shown += [(name, SHORT.get(name, name)) for name in args.add_row]
    canvas = Canvas(2 * (size + 110) + 40, size + 120, "B3 risk-coverage")
    for j, scheme in enumerate(("stock", "refit")):
        panel = Panel(canvas, 70 + j * (size + 110), 60, size, f"{scheme} calibration", ytop=top)
        risk_coverage(panel, [(label, rows[name, scheme]) for name, label in shown], top)
        panel.labels("coverage (most confident first)", "selective error")
    legend(canvas, 70, 22, [label for _, label in shown])
    canvas.save(args.plots / "risk_coverage.svg")

    others = [name for name in names if name != REFERENCE]
    canvas = Canvas(len(others) * (size + gap) + 40, size + 120, "B3 option-score drift vs E0")
    limit = 1.0
    edges = np.linspace(-limit, limit, 41)
    for i, name in enumerate(others):
        deltas = []
        for ref, test in zip(values[REFERENCE], values[name], strict=True):
            delta = np.asarray(test) - np.asarray(ref)
            deltas.extend(delta - delta.mean())
        flat = np.clip(np.asarray(deltas), -limit, limit)
        counts, _ = np.histogram(flat, edges)
        share = counts / len(flat)
        panel = Panel(
            canvas,
            70 + i * (size + gap),
            40,
            size,
            f"{SHORT.get(name, ROWS[name].label)}: RMSE "
            f"{float(np.sqrt(np.mean(np.square(deltas)))):.3f}",
            xspan=(-limit, limit),
        )
        peak = max(float(np.max(share)), 1e-9)
        width = panel.size / (len(edges) - 1)
        for b, value in enumerate(share):
            if not counts[b]:
                continue
            left, top_y = panel.px(b / (len(edges) - 1), value / peak)
            canvas.add(
                f'<rect x="{left + 0.5:.1f}" y="{top_y:.1f}" width="{width - 1:.1f}" '
                f'height="{panel.y + panel.size - top_y:.1f}" rx="1" fill="var(--series-1)">'
                f"<title>{edges[b]:+.2f} to {edges[b + 1]:+.2f}: {value:.1%} of option scores"
                "</title></rect>"
            )
        panel.labels(f"centered score difference (clipped to ±{limit:g})", "share of peak bin")
    canvas.save(args.plots / "score_drift.svg")
    print(f"wrote {sorted(p.name for p in args.plots.glob('*.svg'))}")


if __name__ == "__main__":
    main()
