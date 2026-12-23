"""CPU vs GPU timing of the full link, from 1e4 to 1e8 bits.

Each measurement sends N random bits through the whole chain
(bits -> encoder -> modulator -> channel -> demodulator -> decoder -> error count)
once on the NumPy reference and once on the CUDA kernels, and reports wall-clock
time, throughput and speedup. The GPU is warmed up first so JIT compilation is
not timed. Small sizes take the best of several repeats.

    python benchmark.py                       # needs an NVIDIA GPU
    python benchmark.py --update-readme       # also rewrite the table in README.md
    python benchmark.py --cpu-only            # CPU column only, no GPU needed
    python benchmark.py --cudasim --sizes 1e4 # check the GPU path on the simulator
"""
from __future__ import annotations

import argparse
import csv
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from config import DEFAULT_SEED, PROJECT_DIR, RESULTS_DIR, SimConfig
from gpu import CudaUnavailableError, enable_simulator, require_cuda, simulator_enabled

DEFAULT_SIZES = ["1e4", "1e5", "1e6", "1e7", "1e8"]
BENCH_SNR_DB = 6.0
README_START = "<!-- benchmark:start -->"
README_END = "<!-- benchmark:end -->"


@dataclass
class Row:
    bits: int
    cpu_s: float
    gpu_s: float | None

    @property
    def speedup(self) -> float | None:
        return self.cpu_s / self.gpu_s if self.gpu_s else None


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CPU vs GPU benchmark of the full link")
    p.add_argument("--sizes", nargs="+", default=DEFAULT_SIZES, help="bit counts, e.g. 1e4 1e6 1e8")
    p.add_argument("--mod", default="bpsk")
    p.add_argument("--code", default="none")
    p.add_argument("--repeats", type=int, default=3, help="best-of repeats below 1e7 bits")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--update-readme", action="store_true", help="rewrite the README benchmark table")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    backend = p.add_mutually_exclusive_group()
    backend.add_argument("--cpu-only", action="store_true", help="time the NumPy reference only")
    backend.add_argument("--cudasim", action="store_true", help="GPU path on the CUDA simulator")
    return p.parse_args(argv)


def cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def best_time(run, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - t0)
    return best


def time_size(cfg: SimConfig, n: int, use_gpu: bool, repeats: int) -> Row:
    from link import CpuLink, GpuLink

    cfg_n = replace(cfg, total_bits=n)
    reps = repeats if n < 10**7 else 1
    cpu_link = CpuLink(cfg_n)
    cpu_s = best_time(lambda: cpu_link.run_point(BENCH_SNR_DB), reps)
    gpu_s = None
    if use_gpu:
        gpu_link = GpuLink(cfg_n)
        # run_point copies the error count back each chunk, so the GPU is
        # synchronised when it returns.
        gpu_s = best_time(lambda: gpu_link.run_point(BENCH_SNR_DB), reps)
    return Row(n, cpu_s, gpu_s)


def warm_up(cfg: SimConfig) -> None:
    # Compile every kernel once so JIT time is not counted.
    from link import GpuLink

    GpuLink(replace(cfg, total_bits=10_000)).run_point(BENCH_SNR_DB)


def fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    return f"{seconds * 1e3:.1f} ms" if seconds < 1 else f"{seconds:.2f} s"


def fmt_rate(bits: int, seconds: float | None) -> str:
    return "—" if seconds is None else f"{bits / seconds / 1e6:.1f}"


def markdown_table(rows: list[Row], cfg: SimConfig, cpu: str, gpu: str) -> str:
    lines = [
        f"Full link, {cfg.mod.upper()} + code `{cfg.code}`, $E_b/N_0$ = {BENCH_SNR_DB:g} dB. "
        f"CPU: {cpu} (NumPy). GPU: {gpu}.",
        "",
        "| bits | CPU time | GPU time | CPU Mbit/s | GPU Mbit/s | speedup |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        sp = "—" if r.speedup is None else f"{r.speedup:.1f}×"
        lines.append(f"| {r.bits:.0e} | {fmt_s(r.cpu_s)} | {fmt_s(r.gpu_s)} | "
                     f"{fmt_rate(r.bits, r.cpu_s)} | {fmt_rate(r.bits, r.gpu_s)} | {sp} |")
    return "\n".join(lines)


def write_csv(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bits", "cpu_s", "gpu_s", "speedup"])
        for r in rows:
            w.writerow([r.bits, f"{r.cpu_s:.6f}", "" if r.gpu_s is None else f"{r.gpu_s:.6f}",
                        "" if r.speedup is None else f"{r.speedup:.3f}"])


def update_readme(table: str) -> bool:
    readme = PROJECT_DIR / "README.md"
    text = readme.read_text()
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.S)
    if not pattern.search(text):
        return False
    readme.write_text(pattern.sub(lambda _: f"{README_START}\n{table}\n{README_END}", text))
    return True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cudasim:
        enable_simulator()
    use_gpu = not args.cpu_only
    gpu = "not measured"
    if use_gpu:
        try:
            gpu = require_cuda()
        except CudaUnavailableError as exc:
            print(f"error: {exc}\nTo time the CPU side alone: python benchmark.py --cpu-only",
                  file=sys.stderr)
            return 1

    cfg = SimConfig(mod=args.mod, code=args.code, seed=args.seed)
    if simulator_enabled():
        cfg = cfg.for_simulator()
        print("note: CUDA simulator, so GPU times measure Python emulation, not GPU speed")
    sizes = [int(float(s)) for s in args.sizes]
    cpu = cpu_name()
    print(f"CPU: {cpu}\nGPU: {gpu}\nLink: {cfg.mod.upper()} + {cfg.code}, Eb/N0 {BENCH_SNR_DB:g} dB\n")

    if use_gpu:
        warm_up(cfg)
    print(f"{'bits':>8} {'CPU':>10} {'GPU':>10} {'CPU Mb/s':>9} {'GPU Mb/s':>9} {'speedup':>8}")
    rows = []
    for n in sizes:
        r = time_size(cfg, n, use_gpu, args.repeats)
        rows.append(r)
        sp = "—" if r.speedup is None else f"{r.speedup:.1f}x"
        print(f"{n:8.0e} {fmt_s(r.cpu_s):>10} {fmt_s(r.gpu_s):>10} {fmt_rate(n, r.cpu_s):>9} "
              f"{fmt_rate(n, r.gpu_s):>9} {sp:>8}", flush=True)

    write_csv(args.out / "benchmark.csv", rows)
    print(f"\nSaved: {args.out / 'benchmark.csv'}")
    if args.update_readme:
        ok = update_readme(markdown_table(rows, cfg, cpu, gpu))
        print("README.md benchmark table updated" if ok else "README.md has no benchmark markers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
