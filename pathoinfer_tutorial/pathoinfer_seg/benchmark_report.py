"""Summarise benchmark.py's results: writes benchmark/summary.md, model.png and speed_accuracy.png.

    env -u PYTHONPATH uv run python benchmark_report.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import tifffile
from benchmark import FORMATS, OUT, SLIDE_SET

WORKERS, REFERENCE = 2, "onnx"
COLOR = {"fp32": "#257de0", "fp16": "#f47230", "fp8": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def precision(fmt: str) -> str:
    return fmt.split("_")[1] if "_" in fmt else "fp32"


def table(head: list[str], body: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *body]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def spread(values: pl.Series, digits: int = 0) -> str:
    return f"{values.median():.{digits}f} ({values.min():.{digits}f}-{values.max():.{digits}f})"


def labels(run: str, slide: str) -> np.ndarray:
    with tifffile.TiffFile(next((OUT / "runs" / run).glob(f"{slide}*.labels.tiff"))) as tiff:
        return tiff.series[0].levels[0].asarray()


def dice(formats: list[str], run: str) -> tuple[list[str], dict[str, list[float]]]:
    """Dice per class against the fp32 ONNX run, over the pixels of all slides together."""
    names: dict[int, str] = {}
    for path in (OUT / "runs" / run.format(REFERENCE)).glob("*.summary.json"):
        classes = json.loads(path.read_text())["classes"]
        names |= {c["class_id"]: name for name, c in classes.items()}
    ids = sorted(names)
    counts = {f: np.zeros((len(ids), 2)) for f in formats}
    for slide in SLIDE_SET:
        ref = labels(run.format(REFERENCE), slide)
        ref_n = np.bincount(ref.ravel(), minlength=256)[ids]
        for f in formats:
            out = labels(run.format(f), slide)
            both = np.bincount(ref[out == ref], minlength=256)[ids]
            counts[f][:, 0] += 2 * both
            counts[f][:, 1] += ref_n + np.bincount(out.ravel(), minlength=256)[ids]
    return [names[i] for i in ids], {f: list(c[:, 0] / c[:, 1]) for f, c in counts.items()}


def axes(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    return fig, ax


def main() -> None:
    model, jobs, slides = (pl.read_csv(OUT / f"{n}.csv") for n in ("model", "jobs", "slides"))
    n = len(SLIDE_SET)
    full = jobs.filter(slides=n, workers=WORKERS)
    formats = [f for f in FORMATS if f in full["format"]]
    names, scores = dice(formats, f"{{}}-w{WORKERS}-n{n}-r0")
    base = full.filter(format=REFERENCE)["wall_s"][0]

    body, stages = [], []
    for f in formats:
        job = full.filter(format=f).row(0, named=True)
        s = slides.filter(format=f, workers=WORKERS, slides=n)
        per_tile, fixed = np.polyfit(s["tiles"], s["wall_s"], 1)
        r2 = np.corrcoef(s["tiles"], s["wall_s"])[0, 1] ** 2
        body.append([
            f"`{f}`", f"{job['tiles_per_s']:.0f}", f"{job['wall_s'] / 60:.1f} min", f"{base / job['wall_s']:.1f}x",
            f"{fixed:.1f} s", f"{per_tile * 1e3:.2f} ms", f"{r2:.3f}",
            f"{job['peak_ram_gb']:.1f} GB", f"{job['peak_vram_gb']:.1f} GB", f"{min(scores[f]):.3f}",
        ])  # fmt: skip
        total = s.select(pl.col("^.*_s$").sum()).row(0, named=True)
        parts = ["infer_s", "stitch_finalize_s", "write_s", "start_s", "grid_s", "read_s"]
        stages.append([f"`{f}`", *(f"{100 * total[p] / job['wall_s']:.0f}%" for p in parts)])
    out = ["### Whole job", table(["Format", "Tiles/s", "Total", "Speedup", "Fixed cost per slide", "Time per tile", "Fit R²", "Peak RAM", "Peak VRAM", "Worst-class Dice"], body)]
    out += ["### Where the time goes", table(["Format", "Model", "Final stitching", "Writing", "Starting readers", "Finding tissue", "Waiting for tiles"], stages)]
    out += ["### Dice against fp32", table(["Format", *names], [[f"`{f}`", *(f"{d:.3f}" for d in scores[f])] for f in formats])]

    small = jobs.filter(slides=3, workers=WORKERS)
    out += ["### Run-to-run variation (3 slides)", table(["Format", "Runs", "Tiles/s: median (range)"], [[f"`{f}`", len(g), spread(g["tiles_per_s"])] for f in formats if len(g := small.filter(format=f))])]

    at32 = [(f, model.filter(format=f, batch=32)) for f in FORMATS]
    out += ["### Model alone, batch 32", table(
        ["Format", "Tiles/s", "p50", "p95", "p99", "Load", "First batch", "Warmup cost", "Peak RAM", "Peak VRAM"],
        [[f"`{f}`", spread(g["tiles_per_s"]), *(f"{g[c].median():.1f} ms" for c in ("p50_ms", "p95_ms", "p99_ms")),
          f"{g['load_s'].median():.1f} s", f"{g['first_ms'].median():.0f} ms", f"{g['warmup_cost_ms'].median() / 1e3:.2f} s",
          f"{g['peak_ram_gb'].max():.1f} GB", f"{g['peak_vram_gb'].max():.1f} GB"] for f, g in at32 if len(g)],
    )]  # fmt: skip
    batches = sorted(model["batch"].unique())
    med = model.group_by("format", "batch").agg(pl.col("tiles_per_s").median(), pl.col("peak_vram_gb").max())
    cell = lambda f, b: med.filter(format=f, batch=b)  # noqa: E731
    out += ["### Model alone, by batch size (tiles/s, peak VRAM)", table(
        ["Format", *(f"Batch {b}" for b in batches)],
        [[f"`{f}`", *(f"{c['tiles_per_s'][0]:.0f}, {c['peak_vram_gb'][0]:.1f} GB" if len(c := cell(f, b)) else "-" for b in batches)] for f in FORMATS],
    )]  # fmt: skip
    workers = jobs.filter(format="trt_fp16", slides=3, repeat=0).sort("workers")
    out += ["### Number of readers (`trt_fp16`, 3 slides)", table(["Readers", "Tiles/s", "Peak RAM"], [[r["workers"], f"{r['tiles_per_s']:.0f}", f"{r['peak_ram_gb']:.1f} GB"] for r in workers.iter_rows(named=True)])]
    (OUT / "summary.md").write_text("\n\n".join(out) + "\n")

    fig, ax = axes("Model alone: throughput by batch size", "Batch size", "Tiles per second")
    for f in FORMATS:
        g = med.filter(format=f).sort("batch")
        if len(g):
            ax.plot(range(len(g)), g["tiles_per_s"], color=COLOR[precision(f)], linewidth=2, marker="o", markersize=7, markeredgecolor="white", linestyle="-" if f.startswith("trt") else "--")
            ax.annotate(f, (len(g) - 1, g["tiles_per_s"][-1]), xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(batches)), batches)
    ax.set_ylim(0)
    ax.set_xlim(-0.1, len(batches) - 0.55)
    keys = [plt.Line2D([], [], color=c, linewidth=2, label=p) for p, c in COLOR.items()]
    keys += [plt.Line2D([], [], color=MUTED, linewidth=2, linestyle=s, label=t) for s, t in (("-", "TensorRT"), ("--", "ONNX Runtime"))]
    ax.legend(handles=keys, ncols=5, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), labelcolor=MUTED)
    fig.savefig(OUT / "model.png", bbox_inches="tight", facecolor="white")

    fig, ax = axes(f"Whole job on {n} slides: speed against accuracy", "Tiles per second, end to end", "Worst-class Dice against fp32 (axis starts at 0.9)")
    for f in formats:
        x = full.filter(format=f)["tiles_per_s"][0]
        ax.scatter(x, min(scores[f]), s=90, color=COLOR[precision(f)], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f, (x, min(scores[f])), xytext=(0, 9 if f == "trt" else -16), textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.set_xlim(0, full["tiles_per_s"].max() * 1.15)
    ax.axhline(0.97, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate("0.97: pathoinfer's parity limit", (4, 0.971), color=MUTED, fontsize=8)
    ax.set_ylim(0.9, 1.01)
    fig.savefig(OUT / "speed_accuracy.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
