"""Command-line entry point: run a BER-vs-SNR sweep and compare it with theory.

Examples:
    python main.py --mod bpsk --code none --snr 0 10 --bits 1e7
    python main.py --cpu --snr 0 8           # NumPy reference, no GPU needed
    python main.py --cudasim --bits 1e5      # CUDA kernels on the CPU simulator

Results go to results/ber_<mod>_<code>.csv and .png.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

from config import DEFAULT_SEED, RESULTS_DIR, SimConfig
from gpu import CudaUnavailableError, enable_simulator, require_cuda, simulator_enabled


def bit_count(text: str) -> int:
    """Parse '1e7' or '10000000' into an int."""
    value = int(float(text))
    if value <= 0:
        raise argparse.ArgumentTypeError("bit count must be positive")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPU-accelerated digital communication link simulator")
    p.add_argument("--mod", default="bpsk", help="modulation: bpsk")
    p.add_argument("--code", default="none", help="channel code: none, hamming, rs")
    p.add_argument("--snr", nargs=2, type=float, default=[0.0, 10.0], metavar=("START", "STOP"),
                   help="Eb/N0 range in dB (inclusive)")
    p.add_argument("--step", type=float, default=1.0, help="Eb/N0 step in dB")
    p.add_argument("--bits", type=bit_count, default=1_000_000, help="info bits per SNR point")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--blocks", type=int, default=None, help="CUDA blocks (default from config)")
    p.add_argument("--threads", type=int, default=None, help="CUDA threads per block")
    p.add_argument("--burst", action="store_true", help="burst-noise channel")
    p.add_argument("--demo-text", default=None, help="send a text message through the link")
    p.add_argument("--out", type=Path, default=RESULTS_DIR, help="output directory")
    backend = p.add_mutually_exclusive_group()
    backend.add_argument("--cpu", action="store_true", help="use the NumPy reference (no GPU)")
    backend.add_argument("--cudasim", action="store_true",
                         help="run CUDA kernels on Numba's CPU simulator (slow)")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> SimConfig:
    cfg = SimConfig(mod=args.mod, code=args.code, snr_start_db=args.snr[0],
                    snr_stop_db=args.snr[1], snr_step_db=args.step, total_bits=args.bits,
                    seed=args.seed, burst=args.burst)
    if simulator_enabled():
        cfg = cfg.for_simulator()
    overrides = {k: v for k, v in (("blocks", args.blocks), ("threads", args.threads)) if v}
    return replace(cfg, **overrides)


def write_csv(path: Path, points, theory) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ebn0_db", "bits", "errors", "ber", "theory_ber"])
        for i, pt in enumerate(points):
            th = "" if theory is None else f"{theory[i]:.6e}"
            w.writerow([pt.ebn0_db, pt.bits, pt.errors, f"{pt.ber:.6e}", th])


def print_header(cfg: SimConfig, backend: str, use_gpu: bool) -> None:
    grid = f"   grid={cfg.blocks}x{cfg.threads}" if use_gpu else ""
    print(f"Backend : {backend}")
    print(f"Link    : {cfg.mod.upper()} + code={cfg.code}{' + burst' if cfg.burst else ''}")
    print(f"Bits/pt : {cfg.total_bits:,}   seed={cfg.seed}{grid}")
    print(f"{'Eb/N0 dB':>9} {'bits':>12} {'errors':>10} {'sim BER':>11} {'theory':>11} {'sim/th':>7}")


def run_ber(cfg: SimConfig, use_gpu: bool, out_dir: Path) -> None:
    from link import make_link
    from plots import Curve, plot_ber
    from theory import theoretical_ber

    snr = cfg.snr_points()
    theory = theoretical_ber(cfg.mod, cfg.code, snr, use_gpu=use_gpu)
    done: list = []  # points finished so far; indexes the theory array

    def report(pt) -> None:
        th = theory[len(done)] if theory is not None else float("nan")
        done.append(pt)
        ratio = pt.ber / th if th > 0 else float("nan")
        print(f"{pt.ebn0_db:9.2f} {pt.bits:12,d} {pt.errors:10,d} {pt.ber:11.3e} "
              f"{th:11.3e} {ratio:7.3f}", flush=True)

    t0 = time.perf_counter()
    points = make_link(cfg, use_gpu).run_curve(snr, progress=report)
    print(f"Elapsed : {time.perf_counter() - t0:.2f} s")

    stem = f"ber_{cfg.mod}_{cfg.code}{'_burst' if cfg.burst else ''}"
    write_csv(out_dir / f"{stem}.csv", points, theory)
    curves = [Curve(f"{cfg.mod.upper()} {cfg.code} (simulated)", snr, [p.ber for p in points])]
    if theory is not None:
        curves.append(Curve(f"{cfg.mod.upper()} {cfg.code} (theory)", snr, theory, theory=True))
    uncoded = theoretical_ber(cfg.mod, "none", snr, use_gpu=use_gpu) if cfg.code != "none" else None
    if uncoded is not None:  # reference line: the gap to it is the coding gain
        curves.append(Curve(f"{cfg.mod.upper()} uncoded (theory)", snr, uncoded,
                            theory=True, color=1))
    png = plot_ber(curves, out_dir / f"{stem}.png", title=f"{cfg.mod.upper()} / {cfg.code}")
    print(f"Saved   : {out_dir / (stem + '.csv')}, {png}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cudasim:
        enable_simulator()  # must happen before anything imports numba.cuda
    use_gpu = not args.cpu
    backend = "NumPy CPU reference"
    if use_gpu:
        try:
            backend = require_cuda()
        except CudaUnavailableError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args.demo_text is not None:
        print("error: --demo-text is not implemented yet", file=sys.stderr)
        return 2
    cfg = build_config(args)
    print_header(cfg, backend, use_gpu)
    try:
        run_ber(cfg, use_gpu, args.out)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
