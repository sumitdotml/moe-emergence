"""
Draw Figures

Draws 4 candidate figures for the report as PNG files.

1. Eval LM loss over training, the 10,000-step dense run against moe-main.
2. Expert share per domain in each MoE layer, trained router against the
   untrained router on seed 42.
3. Expert share per Python token type in each MoE layer, the same 2 routers.
4. Eval LM loss and math loss at step 9,800 for the 9 seed runs.

Figures 1 and 4 read each run's metrics.jsonl. Figures 2 and 3 read the JSON
files saved by the step-0 routing check and the random gate check. Each figure
is drawn as an SVG page and saved by Chrome without a window, in the style of
the vLLM prefix-cache report. Set ``CHROME_PATH`` if Chrome is not found.

The fonts are Source Serif 4 and JetBrains Mono, read from ``--fonts`` as
``SourceSerif4Variable-Roman.ttf.woff2`` and ``JetBrainsMono-Regular.woff2``.

Usage:
    uv run python -m scripts.draw_figures --checkpoints checkpoints \\
        --step0 step0-fractions.json --token-types token-type-fractions.json \\
        --fonts path/to/fonts --out figures/candidates
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from moe_emergence.analysis import load_metrics_jsonl, routing_information

BG, INK, SOFT, FRAME = "#FFFFFF", "#1B2430", "#566070", "#B9C0CA"
LIGHT, GRID = "#F3F5F8", "#FFFFFF"
DENSE, LEARNED, SPLIT = "#768191", "#0066C0", "#824665"
# ending each grid's color scale on a darker shade of its router's color
LEARNED_DEEP = "#06305F"
# using darker shades for text, so thin letters stay readable
DENSE_T = "#566070"
TITLE, LABEL, TICK = 17, 15, 14
WIDTH = 1120
RIGHT = WIDTH - 48

LAYERS = [8, 9, 10, 11]
DOMAINS = ["code", "math", "prose"]
TOKEN_TYPES = ["KEYWORD", "NAME", "NUMBER", "STRING", "OP", "COMMENT"]
SEEDS = [42, 123, 456]
MODELS = [
    ("dense", "Dense", DENSE, DENSE_T),
    ("moe-main", "MoE, learned router", LEARNED, LEARNED),
    ("moe-token-split", "MoE, fixed token split", SPLIT, SPLIT),
]
CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
)


def text(x, y, s, size=LABEL, fill=INK, anchor="middle", mono=False) -> str:
    """
    Draws 1 line of text.

    Args:
        x (float): Horizontal anchor.
        y (float): Baseline.
        s (str | int): Text to draw.
        size (int): Font size in px.
        fill (str): Text color.
        anchor (str): ``start``, ``middle`` or ``end``.
        mono (bool): Whether to use JetBrains Mono instead of Source Serif 4.

    Returns:
        str: SVG ``<text>`` element.
    """
    cls = "m" if mono else "t"
    return (
        f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
        f'fill="{fill}" text-anchor="{anchor}">{s}</text>'
    )


def num(x, y, s, size=TICK, fill=SOFT, anchor="middle") -> str:
    """
    Draws a number in JetBrains Mono.

    Args:
        x (float): Horizontal anchor.
        y (float): Baseline.
        s (str | int): Number to draw.
        size (int): Font size in px.
        fill (str): Text color.
        anchor (str): ``start``, ``middle`` or ``end``.

    Returns:
        str: SVG ``<text>`` element.
    """
    return text(x, y, s, size, fill, anchor, mono=True)


def rect(x, y, w, h, fill) -> str:
    """
    Draws a filled rectangle.

    Args:
        x (float): Left edge.
        y (float): Top edge.
        w (float): Width.
        h (float): Height.
        fill (str): Fill color.

    Returns:
        str: SVG ``<rect>`` element.
    """
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'fill="{fill}"/>'
    )


def rule(x1, y1, x2, y2, color=FRAME, width=1.25) -> str:
    """
    Draws a straight line.

    Args:
        x1 (float): Start x.
        y1 (float): Start y.
        x2 (float): End x.
        y2 (float): End y.
        color (str): Stroke color.
        width (float): Stroke width.

    Returns:
        str: SVG ``<line>`` element.
    """
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"/>'
    )


def frame(x0, y0, x1, y1) -> str:
    """
    Draws the outline of a plot area.

    Args:
        x0 (float): Left edge.
        y0 (float): Top edge.
        x1 (float): Right edge.
        y1 (float): Bottom edge.

    Returns:
        str: SVG ``<rect>`` element with no fill.
    """
    return (
        f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
        f'fill="none" stroke="{FRAME}" stroke-width="1.25"/>'
    )


def line(pts, color, width=2) -> str:
    """
    Draws a line through points.

    Args:
        pts (list[tuple[float, float]]): Points in order.
        color (str): Stroke color.
        width (float): Stroke width.

    Returns:
        str: SVG ``<polyline>`` element.
    """
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (
        f'<polyline points="{points}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round"/>'
    )


def dot(x, y, color, r=5) -> str:
    """
    Draws a solid marker.

    Args:
        x (float): Center x.
        y (float): Center y.
        color (str): Fill color.
        r (float): Radius.

    Returns:
        str: SVG ``<circle>`` element.
    """
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>'


def shade(share: float, top: float, mid: str, deep: str) -> str:
    """
    Mixes a cell color from light grey (share 0) through ``mid`` to ``deep``.

    Args:
        share (float): Expert share of the row's tokens.
        top (float): Share that gets the darkest color.
        mid (str): Hex color at 45% of ``top``.
        deep (str): Hex color for the darkest cell.

    Returns:
        str: Hex color.
    """
    t = min(share / top, 1.0)
    lo, hi, t = (LIGHT, mid, t / 0.45) if t < 0.45 else (mid, deep, (t - 0.45) / 0.55)
    a = [int(lo[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(hi[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def axis(values: list[float], step: float) -> list[float]:
    """
    Lists ticks that cover every value, one step apart.

    Args:
        values (list[float]): Values the axis must show.
        step (float): Distance between ticks.

    Returns:
        list[float]: Tick values from the step below the smallest value to the
            step above the largest, rounded to remove float noise.
    """
    lo = math.floor(min(values) / step)
    hi = math.ceil(max(values) / step)
    return [round(i * step, 6) for i in range(lo, hi + 1)]


def draw_training_curves(checkpoints: Path) -> tuple[list[str], int, int]:
    """
    Draws eval LM loss over training for dense-10k and moe-main.

    Args:
        checkpoints (Path): Folder holding the run folders.

    Returns:
        tuple[list[str], int, int]: SVG elements, width and height.
    """
    runs = {}
    for name in ["dense-10k", "moe-main"]:
        df = load_metrics_jsonl(checkpoints / name / "metrics.jsonl")
        df = df.dropna(subset=["eval/lm_loss"])
        runs[name] = list(zip(df["step"], df["eval/lm_loss"]))

    x0, x1, top, bottom = 84, RIGHT, 60, 460
    y_ticks = axis([loss for run in runs.values() for _, loss in run], 0.1)
    y_lo, y_hi = y_ticks[0], y_ticks[-1]

    def at(step, loss):
        return (
            x0 + step / 10_000 * (x1 - x0),
            bottom - (loss - y_lo) / (y_hi - y_lo) * (bottom - top),
        )

    o = [
        text((x0 + x1) / 2, 36, "Eval LM loss during training, every 200 steps", TITLE)
    ]
    for v in y_ticks:
        y = at(0, v)[1]
        o += [rule(x0 - 5, y, x0, y), num(x0 - 10, y + 5, f"{v:.1f}", anchor="end")]
    for step in range(0, 10_001, 2000):
        x = at(step, y_lo)[0]
        o += [rule(x, bottom, x, bottom + 5), num(x, bottom + 24, f"{step:,}")]
    o.append(text((x0 + x1) / 2, bottom + 50, "Training step", TICK, SOFT))
    o.append(frame(x0, top, x1, bottom))
    o.append(line([at(*p) for p in runs["dense-10k"]], DENSE))
    o.append(line([at(*p) for p in runs["moe-main"]], LEARNED))

    # labeling each line at step 7,000, dense above its line and MoE below
    label_step = 7000
    dense_y = at(*next(p for p in runs["dense-10k"] if p[0] == label_step))[1]
    moe_y = at(*next(p for p in runs["moe-main"] if p[0] == label_step))[1]
    x = at(label_step, y_lo)[0]
    o.append(text(x, dense_y - 14, "Dense, 10,000 steps", fill=DENSE_T))
    o.append(text(x, moe_y + 26, "MoE, learned router", fill=LEARNED))
    return o, WIDTH, bottom + 70


def draw_share_grids(
    fractions: dict, labels: list[str], title: str, trained: str, untrained: str
) -> tuple[list[str], int, int]:
    """
    Draws expert-share grids per MoE layer, trained router above untrained.

    Args:
        fractions (dict): Fractions saved by a routing check, keyed by run name,
            layer and label.
        labels (list[str]): Row labels, such as the 3 domains.
        title (str): Figure title.
        trained (str): Run name of the trained router in ``fractions``.
        untrained (str): Run name of the untrained router in ``fractions``.

    Returns:
        tuple[list[str], int, int]: SVG elements, width and height.
    """
    cell_w, cell_h, gap = 26, 22, 34
    grid_w = 8 * cell_w
    x0 = RIGHT - 4 * grid_w - 3 * gap
    rows = [
        ("Trained router (moe-main)", trained, LEARNED, LEARNED, LEARNED_DEEP),
        ("Untrained router, seed 42", untrained, DENSE_T, DENSE, INK),
    ]
    shares = [
        share
        for _, run, _, _, _ in rows
        for li in LAYERS
        for label in labels
        for share in fractions[run][str(li)][label]
    ]
    top_share = -(-max(shares) * 10 // 1) / 10

    o = [text(WIDTH / 2, 36, title, TITLE)]
    y = 64
    for i, li in enumerate(LAYERS):
        o.append(text(x0 + i * (grid_w + gap) + grid_w / 2, y + 16, f"Layer {li}"))
    y += 30
    for row_title, run, color, mid, deep in rows:
        o.append(text(28, y + 16, row_title, fill=color, anchor="start"))
        y += 28
        for r, label in enumerate(labels):
            cy = y + r * cell_h
            o.append(text(x0 - 12, cy + cell_h / 2 + 5, label, TICK, SOFT, "end"))
        for i, li in enumerate(LAYERS):
            gx = x0 + i * (grid_w + gap)
            for r, label in enumerate(labels):
                for e, share in enumerate(fractions[run][str(li)][label]):
                    cx, cy = gx + e * cell_w, y + r * cell_h
                    o.append(
                        rect(
                            cx + 1,
                            cy + 1,
                            cell_w - 2,
                            cell_h - 2,
                            shade(share, top_share, mid, deep),
                        )
                    )
            bits = routing_information(
                [torch.tensor(fractions[run][str(li)][label]) for label in labels]
            )
            o.append(
                num(gx + grid_w / 2, y + len(labels) * cell_h + 22, f"{bits:.3f} bits")
            )
        y += len(labels) * cell_h + 48

    o.append(text(x0 - 12, y + 2, "Expert", TICK, SOFT, "end"))
    for i in range(len(LAYERS)):
        gx = x0 + i * (grid_w + gap)
        o += [num(gx + (e + 0.5) * cell_w, y + 2, e) for e in range(8)]

    # drawing 1 color key per router with the uniform share of 1/8 marked
    y += 34
    key_x, key_w, steps = x0, 2 * grid_w + gap, 60
    for k, (_, _, _, mid, deep) in enumerate(rows):
        for s in range(steps):
            o.append(
                rect(
                    key_x + s * key_w / steps,
                    y + k * 7,
                    key_w / steps + 0.5,
                    7,
                    shade((s + 0.5) / steps * top_share, top_share, mid, deep),
                )
            )
    # starting the uniform label at its tick, so it never runs into the 0
    for v, name, anchor in [
        (0.0, "0", "middle"),
        (0.125, "1/8, uniform", "start"),
        (top_share, f"{top_share:.1f}", "middle"),
    ]:
        kx = key_x + v / top_share * key_w
        offset = -4 if anchor == "start" else 0
        o += [
            rule(kx, y + 14, kx, y + 19, SOFT),
            num(kx + offset, y + 36, name, anchor=anchor),
        ]
    o.append(text(key_x - 12, y + 12, "Share of row", TICK, SOFT, "end"))
    return o, WIDTH, y + 52


def draw_seed_runs(checkpoints: Path) -> tuple[list[str], int, int]:
    """
    Draws eval LM loss and math loss at step 9,800 for the 9 seed runs.

    Args:
        checkpoints (Path): Folder holding the ``<model>-s<seed>`` run folders.

    Returns:
        tuple[list[str], int, int]: SVG elements, width and height.
    """
    values = {}
    for model, *_ in MODELS:
        for seed in SEEDS:
            df = load_metrics_jsonl(checkpoints / f"{model}-s{seed}" / "metrics.jsonl")
            row = df[df["step"] == 9800].dropna(subset=["eval/lm_loss"]).iloc[0]
            values[model, seed] = (row["eval/lm_loss"], row["eval/loss_math"])

    panels = [
        ("Eval LM loss, step 9,800", 0, 0.01),
        ("Math eval loss, step 9,800", 1, 0.05),
    ]
    label_w, top, row_h = 210, 64, 56
    bottom = top + len(MODELS) * row_h
    panel_w = (RIGHT - label_w - 72) / 2
    o = []
    for p, (title, k, step) in enumerate(panels):
        x0 = label_w + p * (panel_w + 72)
        x1 = x0 + panel_w
        x_ticks = axis([v[k] for v in values.values()], step)
        lo, hi = x_ticks[0], x_ticks[-1]

        def at(v, x0=x0, x1=x1, lo=lo, hi=hi):
            return x0 + (v - lo) / (hi - lo) * (x1 - x0)

        o.append(text((x0 + x1) / 2, 40, title, TITLE))
        o.append(frame(x0, top, x1, bottom))
        for v in x_ticks:
            o += [
                rule(at(v), bottom, at(v), bottom + 5),
                num(at(v), bottom + 24, f"{v:.2f}"),
            ]
        for m, (model, name, color, text_color) in enumerate(MODELS):
            cy = top + (m + 0.5) * row_h
            if p == 0:
                o.append(
                    text(label_w - 16, cy + 5, name, fill=text_color, anchor="end")
                )
            for s, seed in enumerate(SEEDS):
                o.append(dot(at(values[model, seed][k]), cy + (s - 1) * 10, color, 4.5))
    o.append(
        text(
            label_w,
            bottom + 52,
            "1 dot per seed, 42, 123 and 456 from top",
            TICK,
            SOFT,
            "start",
        )
    )
    return o, WIDTH, bottom + 70


def page(body: list[str], w: int, h: int, fonts: Path, script: str = "") -> str:
    """
    Wraps SVG elements in an HTML page that loads the fonts.

    Args:
        body (list[str]): SVG elements.
        w (int): Width in px.
        h (int): Height in px.
        fonts (Path): Folder holding the 2 font files.
        script (str): Optional ``<script>`` to run on the page.

    Returns:
        str: HTML source.
    """
    serif = (fonts / "SourceSerif4Variable-Roman.ttf.woff2").resolve().as_uri()
    mono = (fonts / "JetBrainsMono-Regular.woff2").resolve().as_uri()
    elements = "\n".join(body)
    return f"""<!doctype html><meta charset="utf-8"><style>
@font-face{{font-family:"Source Serif 4";src:url("{serif}");font-weight:200 900}}
@font-face{{font-family:"JetBrains Mono";src:url("{mono}")}}
html,body{{margin:0;background:{BG}}}svg{{display:block}}
.t{{font-family:"Source Serif 4";font-variant-numeric:lining-nums tabular-nums}}
.m{{font-family:"JetBrains Mono";font-variant-ligatures:none}}</style>
<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
{elements}
</svg>{script}
"""


def run_chrome(chrome: str, html: Path, *args: str) -> str:
    """
    Opens a page in Chrome without a window.

    Args:
        chrome (str): Path to Chrome.
        html (Path): Page to open.
        *args (str): Extra flags, such as ``--screenshot``.

    Returns:
        str: What Chrome printed to stdout.
    """
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--virtual-time-budget=4000",
        *args,
        html.as_uri(),
    ]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def check_fonts(chrome: str, html: Path, fonts: Path) -> None:
    """
    Stops if Chrome can't load both fonts, since it would fall back silently.

    Args:
        chrome (str): Path to Chrome.
        html (Path): Temporary page to write.
        fonts (Path): Folder holding the 2 font files.
    """
    script = """<script>Promise.all([...document.fonts].map(f => f.load())).then(
() => { document.body.innerHTML = `<pre>${[...document.fonts].map(f => f.status)}</pre>`; },
() => { document.body.innerHTML = "<pre>error</pre>"; })</script>"""
    body = [text(0, 20, "a"), num(0, 40, "1")]
    html.write_text(page(body, 100, 100, fonts, script), encoding="utf-8")
    if "<pre>loaded,loaded</pre>" not in run_chrome(chrome, html, "--dump-dom"):
        raise SystemExit(f"Chrome could not load the fonts in {fonts}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("checkpoints"), help="folder of runs"
    )
    parser.add_argument("--step0", type=Path, required=True, help="step-0 check JSON")
    parser.add_argument(
        "--token-types", type=Path, required=True, help="random gate check JSON"
    )
    parser.add_argument("--fonts", type=Path, required=True, help="folder of fonts")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    args = parser.parse_args()

    candidates = [os.environ.get("CHROME_PATH"), *CHROME_CANDIDATES]
    found = [shutil.which(c) for c in candidates if c]
    chrome = next((c for c in found if c), None)
    if chrome is None:
        raise SystemExit("Chrome not found. Set CHROME_PATH to its program file.")

    with open(args.step0) as f:
        step0 = json.load(f)
    with open(args.token_types) as f:
        token_types = json.load(f)
    figures = {
        "training_curves_dense10k.png": draw_training_curves(args.checkpoints),
        "domain_routing_trained_vs_step0.png": draw_share_grids(
            step0,
            DOMAINS,
            "Share of each domain's eval tokens sent to each expert",
            "trained (moe-main)",
            "untrained, seed 42",
        ),
        "token_type_routing_trained_vs_step0.png": draw_share_grids(
            token_types,
            TOKEN_TYPES,
            "Share of each Python token type sent to each expert, code eval files",
            "trained (moe-main), own router",
            "untrained, seed 42, own router",
        ),
        "seed_runs_step9800.png": draw_seed_runs(args.checkpoints),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "figure.html"
        check_fonts(chrome, html, args.fonts)
        for name, (body, w, h) in figures.items():
            html.write_text(page(body, w, h, args.fonts), encoding="utf-8")
            run_chrome(
                chrome,
                html,
                "--force-device-scale-factor=3",
                f"--window-size={w},{h}",
                f"--screenshot={(args.out / name).resolve()}",
            )
            print(args.out / name)


if __name__ == "__main__":
    main()
