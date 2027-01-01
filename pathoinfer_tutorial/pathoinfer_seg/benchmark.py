"""Compare the model formats of export.sh on speed and memory, for processing many slides.

    env -u PYTHONPATH uv run python benchmark.py model    # the model alone
    env -u PYTHONPATH uv run python benchmark.py slides   # whole jobs: `pathoinfer run`

Every run is a new process, one at a time, in shuffled order. Rows are appended to
benchmark/model.csv, benchmark/jobs.csv and benchmark/slides.csv; runs already there are
skipped, so an interrupted benchmark continues. RAM is the PSS of the process and all its
children (readers included; shared pages counted once); VRAM is NVML's figure for those
processes. Model files are read once before timing, so load times exclude the disk.
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "benchmark"
MODEL = HERE / "models/TIGER_seg_exp01"
FORMATS = {
    "onnx": "", "onnx_fp16": "_fp16", "trt": "_trt",
    "trt_fp16": "_fp16_trt", "onnx_fp8": "_fp8", "trt_fp8": "_fp8_trt",
}  # fmt: skip
SLIDES = Path("/home/kevinteng/Desktop/dataset/tiger-training/pathotrain_TIGER/val/slides")
# 10 validation slides from 2,115 to 25,679 tissue tiles
SLIDE_SET = [
    "TCGA-A7-A26I", "TCGA-A8-A09X", "TCGA-AC-A2BK", "TCGA-AC-A2QH", "TCGA-E2-A158",
    "TCGA-C8-A131", "TCGA-AN-A0AT", "TCGA-OL-A5D6", "TCGA-EW-A6SB", "TCGA-D8-A1JG",
]  # fmt: skip


class Monitor(threading.Thread):
    """Peak RAM and VRAM of a process tree, and the GPU's clock and temperature."""

    def __init__(self, pid: int, interval_s: float = 0.25):
        super().__init__(daemon=True)
        self.pid, self.interval_s, self.stop = pid, interval_s, threading.Event()
        self.ram = self.vram = self.temp = 0
        self.clocks: list[int] = []

    def run(self) -> None:
        import psutil
        import pynvml as nv

        nv.nvmlInit()
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        while not self.stop.wait(self.interval_s):
            pids, ram = set(), 0
            try:
                root = psutil.Process(self.pid)
                for p in [root, *root.children(recursive=True)]:
                    try:
                        ram += p.memory_full_info().pss
                        pids.add(p.pid)
                    except psutil.Error:  # a reader that just exited
                        continue
            except psutil.NoSuchProcess:
                return
            self.ram = max(self.ram, ram)
            used = [p.usedGpuMemory or 0 for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu) if p.pid in pids]
            self.vram = max(self.vram, sum(used))
            self.temp = max(self.temp, nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU))
            if nv.nvmlDeviceGetUtilizationRates(gpu).gpu > 50:
                self.clocks.append(nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM))

    def result(self) -> dict:
        self.stop.set()
        self.join()
        clock = round(sum(self.clocks) / len(self.clocks)) if self.clocks else 0
        return {
            "peak_ram_gb": round(self.ram / 2**30, 2), "peak_vram_gb": round(self.vram / 2**30, 2),
            "gpu_mhz": clock, "gpu_max_c": self.temp,
        }  # fmt: skip


def launch(cmd: list, log: Path) -> dict:
    with log.open("w") as f:
        start = time.perf_counter()
        process = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
        monitor = Monitor(process.pid)
        monitor.start()
        code = process.wait()
        wall = time.perf_counter() - start
    if code:
        sys.exit(f"{cmd} failed with {code}; see {log}")
    return {"wall_s": round(wall, 2), **monitor.result()}


def rows(name: str) -> list[dict]:
    path = OUT / f"{name}.csv"
    return list(csv.DictReader(path.open())) if path.exists() else []


def append(name: str, row: dict) -> None:
    path = OUT / f"{name}.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, row)
        if new:
            writer.writeheader()
        writer.writerow(row)


def read_once(fmt: str) -> None:
    """Put the model files in the page cache."""
    for path in Path(f"{MODEL}{FORMATS[fmt]}").iterdir():
        with path.open("rb") as f:
            while f.read(1 << 26):
                pass


def child_model(fmt: str, batch: int, batches: int) -> None:
    """Load, then time each batch from the very first one. Prints one JSON line."""
    import numpy as np
    import torch

    from pathoinfer.config import RuntimeConfig
    from pathoinfer.registry.loader import load_model
    from pathoinfer.runtime.factory import make_runtime

    tiles = torch.from_numpy(np.load(OUT / "tiles.npy")).pin_memory()
    start = time.perf_counter()
    card, folder = load_model(f"{MODEL}{FORMATS[fmt]}")
    runtime = make_runtime(card, folder, RuntimeConfig(device="cuda", batch_size=batch, tensorrt=False))
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    chunks, times = tiles.split(batch), []
    for i in range(batches):
        start = time.perf_counter()
        runtime.predict(chunks[i % len(chunks)])
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    print("\n" + json.dumps({"load_s": load_s, "ms": times}))


def run_model(args: argparse.Namespace) -> None:
    import numpy as np

    from pathoinfer.convert.common import calibration_tiles
    from pathoinfer.registry.loader import load_model

    if not (OUT / "tiles.npy").exists():
        slides = [next(SLIDES.glob(f"{s}*.tif")) for s in SLIDE_SET]
        np.save(OUT / "tiles.npy", calibration_tiles(load_model(MODEL)[0], slides, 64)[0])
    done = {(r["format"], r["batch"], r["repeat"]) for r in rows("model")}
    plan = [(f, b, r) for r in range(args.repeats) for f in args.formats for b in args.batch]
    random.Random(0).shuffle(plan)
    for fmt, batch, repeat in plan:
        if (fmt, str(batch), str(repeat)) in done:
            continue
        read_once(fmt)
        log = OUT / "logs" / f"model-{fmt}-{batch}-{repeat}.log"
        usage = launch([sys.executable, __file__, "_child", fmt, batch, args.batches], log)
        result = json.loads(log.read_text().splitlines()[-1])
        ms, steady = result["ms"], np.array(result["ms"][args.warmup :])
        row = {
            "format": fmt, "batch": batch, "repeat": repeat, "load_s": round(result["load_s"], 2),
            "first_ms": round(ms[0], 1), "second_ms": round(ms[1], 1),
            # extra time the batches before steady state cost
            "warmup_cost_ms": round(sum(ms[: args.warmup]) - args.warmup * float(np.median(steady)), 1),
            "p50_ms": round(float(np.percentile(steady, 50)), 2),
            "p95_ms": round(float(np.percentile(steady, 95)), 2),
            "p99_ms": round(float(np.percentile(steady, 99)), 2),
            "tiles_per_s": round(float(batch * len(steady) / (steady.sum() / 1e3)), 1), **usage,
        }  # fmt: skip
        append("model", row)
        print(row, flush=True)


def run_slides(args: argparse.Namespace) -> None:
    import polars as pl
    import yaml

    done = {(r["format"], r["workers"], r["repeat"], r["slides"]) for r in rows("jobs")}
    plan = [(f, w, r) for r in range(args.repeats) for f in args.formats for w in args.workers]
    random.Random(0).shuffle(plan)
    for fmt, workers, repeat in plan:
        if (fmt, str(workers), str(repeat), str(len(args.slides))) in done:
            continue
        name = f"{fmt}-w{workers}-n{len(args.slides)}-r{repeat}"
        cfg = yaml.safe_load((HERE / "segmentation.yaml").read_text())
        cfg |= {
            "model": f"{MODEL}{FORMATS[fmt]}", "resume": False,
            "slides": [str(next(SLIDES.glob(f"{s}*.tif"))) for s in args.slides],
        }  # fmt: skip
        cfg["loader"]["num_workers"] = workers
        cfg["outputs"]["dir"] = str(OUT / "runs" / name)
        config = OUT / "logs" / f"{name}.yaml"
        config.write_text(yaml.safe_dump(cfg))
        read_once(fmt)
        usage = launch([Path(sys.executable).with_name("pathoinfer"), "run", config], OUT / "logs" / f"{name}.log")
        frame = pl.read_parquet(max((OUT / "runs" / name).glob("batch-*.parquet")))
        if set(frame["status"]) != {"done"}:
            sys.exit(f"{name}: a slide failed; see {OUT / 'logs' / name}.log")
        key = {"format": fmt, "workers": workers, "repeat": repeat, "slides": len(args.slides)}
        for r in frame.iter_rows(named=True):
            times = {k: round(r[k], 3) for k in sorted(r) if k.endswith("_s")}
            append("slides", key | {"slide": Path(r["slide"]).stem[:12], "tiles": r["tiles"], "objects": r["objects"], **times})
        tiles, busy = frame["tiles"].sum(), frame["wall_s"].sum()
        row = key | {
            "tiles": tiles, "tiles_per_s": round(tiles / usage["wall_s"], 1),
            "startup_s": round(usage["wall_s"] - busy, 2), **usage,
        }  # fmt: skip
        append("jobs", row)
        print(row, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    model = modes.add_parser("model")
    model.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    model.add_argument("--batch", type=int, nargs="+", default=[8, 32, 64])
    model.add_argument("--batches", type=int, default=120, help="per run, warmup included")
    model.add_argument("--warmup", type=int, default=20, help="batches left out of the steady state")
    model.add_argument("--repeats", type=int, default=3)
    slides = modes.add_parser("slides")
    slides.add_argument("--formats", nargs="+", choices=FORMATS, default=["onnx", "onnx_fp16", "trt", "trt_fp16", "trt_fp8"])
    slides.add_argument("--workers", type=int, nargs="+", default=[4])
    slides.add_argument("--slides", nargs="+", default=SLIDE_SET, metavar="SLIDE_ID")
    slides.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (run_model if args.mode == "model" else run_slides)(args)


if __name__ == "__main__":
    os.environ.pop("PYTHONPATH", None)  # ROS puts packages on it
    if sys.argv[1:2] == ["_child"]:
        child_model(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
