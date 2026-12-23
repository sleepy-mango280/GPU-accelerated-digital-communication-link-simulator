"""Command-line entry point: run a BER-vs-SNR sweep and compare it with theory.

Examples:
    python main.py --mod bpsk --code none --snr 0 10 --bits 1e7
    python main.py --cpu --snr 0 8           # NumPy reference, no GPU needed
    python main.py --cudasim --bits 1e5      # CUDA kernels on the CPU simulator
    python main.py --mod 16qam --code rs --burst --snr 4 16
    python main.py --mod qpsk --burst --compare none hamming rs --snr 0 14
    python main.py --mod 16qam --constellation --snr 12 12
    python main.py --demo-text "hello world" --snr 3
    python main.py --demo-image --snr 2 8 --step 2

Results go to results/ber_<mod>_<code>[_burst].csv and .png, compare_<mod>[_burst].png,
constellation_<mod>.png and demo_image_<mod>.png.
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
    p.add_argument("--mod", default="bpsk", help="modulation: bpsk, qpsk, 16qam")
    p.add_argument("--code", default=None, help="channel code: none, hamming, rs (default none)")
    p.add_argument("--snr", nargs="+", type=float, default=[0.0, 10.0], metavar="DB",
                   help="Eb/N0 in dB: one value, or START STOP (inclusive, see --step)")
    p.add_argument("--step", type=float, default=1.0, help="Eb/N0 step in dB")
    p.add_argument("--bits", type=bit_count, default=1_000_000, help="info bits per SNR point")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--blocks", type=int, default=None, help="CUDA blocks (default from config)")
    p.add_argument("--threads", type=int, default=None, help="CUDA threads per block")
    p.add_argument("--burst", action="store_true", help="burst-noise (Gilbert-Elliott) channel")
    p.add_argument("--compare", nargs="+", metavar="CODE", default=None,
                   help="run several codes on the same channel and plot them together")
    p.add_argument("--constellation", action="store_true",
                   help="save a received-constellation scatter plot at the first SNR and exit")
    p.add_argument("--demo-text", default=None,
                   help="send a text message through the link and print what arrives "
                        "(all three codes unless --code or --compare is given)")
    p.add_argument("--demo-image", nargs="?", const="", default=None, metavar="PATH",
                   help="send an image (default: built-in test pattern) and save a grid of results")
    p.add_argument("--out", type=Path, default=RESULTS_DIR, help="output directory")
    backend = p.add_mutually_exclusive_group()
    backend.add_argument("--cpu", action="store_true", help="use the NumPy reference (no GPU)")
    backend.add_argument("--cudasim", action="store_true",
                         help="run CUDA kernels on Numba's CPU simulator (slow)")
    args = p.parse_args(argv)
    if len(args.snr) > 2:
        p.error("--snr takes one value or START STOP")
    return args


def build_config(args: argparse.Namespace) -> SimConfig:
    cfg = SimConfig(mod=args.mod, code=args.code or "none", snr_start_db=args.snr[0],
                    snr_stop_db=args.snr[-1], snr_step_db=args.step, total_bits=args.bits,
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
    channel = "burst noise" if cfg.burst else "AWGN"
    print(f"Backend : {backend}")
    print(f"Channel : {channel}   bits/pt={cfg.total_bits:,}   seed={cfg.seed}{grid}")


def channel_tag(cfg: SimConfig) -> str:
    return "_burst" if cfg.burst else ""


def sweep(cfg: SimConfig, use_gpu: bool):
    # Run one code over the SNR grid, printing a row per point. Theory only
    # exists for the AWGN channel; with bursts the column is left empty.
    from link import make_link
    from theory import theoretical_ber

    snr = cfg.snr_points()
    theory = None if cfg.burst else theoretical_ber(cfg.mod, cfg.code, snr, use_gpu=use_gpu)
    done: list = []  # points finished so far; indexes the theory array

    def report(pt) -> None:
        row = f"{pt.ebn0_db:9.2f} {pt.bits:12,d} {pt.errors:10,d} {pt.ber:11.3e}"
        if theory is not None:
            th = theory[len(done)]
            row += f" {th:11.3e} {pt.ber / th if th > 0 else float('nan'):7.3f}"
        done.append(pt)
        print(row, flush=True)

    print(f"\n{cfg.mod.upper()} + {cfg.code}")
    header = f"{'Eb/N0 dB':>9} {'bits':>12} {'errors':>10} {'sim BER':>11}"
    print(header + (f" {'theory':>11} {'sim/th':>7}" if theory is not None else ""))
    t0 = time.perf_counter()
    points = make_link(cfg, use_gpu).run_curve(snr, progress=report)
    print(f"Elapsed : {time.perf_counter() - t0:.2f} s")
    return snr, points, theory


def awgn_reference(cfg: SimConfig, snr, use_gpu: bool, color: int):
    # Uncoded AWGN theory: the baseline for coding gain, and for what bursts cost.
    from plots import Curve
    from theory import theoretical_ber

    ref = theoretical_ber(cfg.mod, "none", snr, use_gpu=use_gpu)
    if ref is None:
        return []
    return [Curve(f"{cfg.mod.upper()} uncoded, AWGN (theory)", snr, ref, theory=True, color=color)]


def run_ber(cfg: SimConfig, use_gpu: bool, out_dir: Path) -> None:
    from plots import Curve, plot_ber

    snr, points, theory = sweep(cfg, use_gpu)
    stem = f"ber_{cfg.mod}_{cfg.code}{channel_tag(cfg)}"
    write_csv(out_dir / f"{stem}.csv", points, theory)
    label = f"{cfg.mod.upper()} {cfg.code}{' + bursts' if cfg.burst else ''}"
    curves = [Curve(f"{label} (simulated)", snr, [p.ber for p in points])]
    if theory is not None:
        curves.append(Curve(f"{label} (theory)", snr, theory, theory=True))
    if cfg.code != "none" or cfg.burst:
        curves += awgn_reference(cfg, snr, use_gpu, color=1)
    png = plot_ber(curves, out_dir / f"{stem}.png", title=label)
    print(f"Saved   : {out_dir / (stem + '.csv')}, {png}")


def run_compare(cfg: SimConfig, codes: list[str], use_gpu: bool, out_dir: Path) -> None:
    from plots import Curve, plot_ber

    curves = []
    for i, code in enumerate(codes):
        code_cfg = replace(cfg, code=code)
        snr, points, theory = sweep(code_cfg, use_gpu)
        write_csv(out_dir / f"ber_{cfg.mod}_{code}{channel_tag(cfg)}.csv", points, theory)
        curves.append(Curve(f"{code} (simulated)", snr, [p.ber for p in points], color=i))
    curves += awgn_reference(cfg, snr, use_gpu, color=len(codes))
    title = f"{cfg.mod.upper()}, {'burst noise' if cfg.burst else 'AWGN'}: " + " vs ".join(codes)
    png = plot_ber(curves, out_dir / f"compare_{cfg.mod}{channel_tag(cfg)}.png", title=title)
    print(f"Saved   : {png}")


def run_constellation(cfg: SimConfig, out_dir: Path) -> None:
    import numpy as np

    import channel
    import modulation
    from plots import plot_constellation

    table = modulation.get_constellation(cfg.mod)
    k = modulation.bits_per_symbol(table)
    rng = np.random.default_rng(cfg.seed)
    tx = modulation.modulate_cpu(rng.integers(0, 2, 4000 * k), table)
    rx = channel.awgn_cpu(tx, channel.ebn0_db_to_sigma(cfg.snr_start_db, k), rng)
    png = plot_constellation(rx, table, out_dir / f"constellation_{cfg.mod}.png",
                             title=f"{cfg.mod.upper()} at Eb/N0 = {cfg.snr_start_db:g} dB (AWGN)")
    print(f"Saved   : {png}")


def run_demo(args: argparse.Namespace, cfg: SimConfig, use_gpu: bool, backend: str) -> None:
    import demo

    codes = args.compare or ([args.code] if args.code else demo.DEFAULT_CODES)
    snrs = cfg.snr_points()
    print(f"Backend : {backend}")
    if args.demo_text is not None:
        demo.run_text_demo(args.demo_text, snrs, codes, cfg, use_gpu)
    if args.demo_image is not None:
        img = demo.load_image(Path(args.demo_image)) if args.demo_image else demo.test_pattern()
        png = demo.run_image_demo(img, snrs, codes, cfg, use_gpu, args.out)
        print(f"Saved   : {png}")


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
    cfg = build_config(args)
    try:
        if args.demo_text is not None or args.demo_image is not None:
            run_demo(args, cfg, use_gpu, backend)
            return 0
        if args.constellation:
            run_constellation(cfg, args.out)
            return 0
        print_header(cfg, backend, use_gpu)
        if args.compare:
            run_compare(cfg, args.compare, use_gpu, args.out)
        else:
            run_ber(cfg, use_gpu, args.out)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
