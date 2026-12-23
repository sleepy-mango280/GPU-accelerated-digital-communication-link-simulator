from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

import bits as bitops
from config import SimConfig, point_seed
from link import Link, info_granule, make_link

DEFAULT_CODES = ["none", "hamming", "rs"]


def send_bits(link: Link, tx: np.ndarray, ebn0_db: float) -> np.ndarray:
    # Pad to whole codewords and symbols with zeros, send, then trim the padding.
    granule = info_granule(link.codec, link.k_mod)
    padded = np.concatenate([tx, np.zeros((-len(tx)) % granule, dtype=np.uint8)])
    link.reseed(point_seed(link.cfg.seed, ebn0_db))
    return link.send(padded, link.sigma(ebn0_db))[: len(tx)]


def printable(text: str) -> str:
    # Corrupted bytes can decode to control characters; keep the terminal sane.
    return "".join(c if c.isprintable() else "·" for c in text)


def run_text_demo(text: str, snrs, codes: list[str], cfg: SimConfig, use_gpu: bool) -> None:
    tx = bitops.text_to_bits(text)
    print(f'Message : "{text}"  ({len(tx)} bits, {cfg.mod.upper()}{", burst noise" if cfg.burst else ""})')
    print(f"{'Eb/N0 dB':>9}  {'code':<8} {'bit errors':>12}  received")
    for snr in snrs:
        for code in codes:
            link = make_link(replace(cfg, code=code), use_gpu)
            rx = send_bits(link, tx, float(snr))
            errors = bitops.count_bit_errors_cpu(tx, rx)
            shown = printable(bitops.bits_to_text(rx))
            print(f"{snr:9.1f}  {code:<8} {errors:>5}/{len(tx):<6}  \"{shown}\"")
        if len(codes) > 1:
            print()


# Image demo

def test_pattern(size: int = 96) -> np.ndarray:
    # Gradient background with a disc, a square and stripes: smooth areas and
    # sharp edges both show bit errors clearly.
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    img = 40 + 120 * x
    img[(x - 0.33) ** 2 + (y - 0.35) ** 2 < 0.04] = 235
    img[(x > 0.58) & (x < 0.88) & (y > 0.55) & (y < 0.85)] = 15
    stripes = (y > 0.78) & (x < 0.45)
    img[stripes] = np.where((np.floor(x[stripes] * 24) % 2) == 0, 250, 0)
    return img.astype(np.uint8)


def load_image(path: Path, max_side: int = 128) -> np.ndarray:
    import matplotlib.pyplot as plt

    img = plt.imread(path)
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.299, 0.587, 0.114])  # luminance
    if img.dtype != np.uint8:
        img = np.clip(img * (255 if img.max() <= 1.0 else 1), 0, 255)
    step = max(1, int(np.ceil(max(img.shape) / max_side)))
    return np.asarray(img[::step, ::step], dtype=np.uint8)


def run_image_demo(img: np.ndarray, snrs, codes: list[str], cfg: SimConfig, use_gpu: bool,
                   out_dir: Path) -> Path:
    from plots import plot_image_grid

    tx = bitops.bytes_to_bits(img.tobytes())
    panels = {}
    for code in codes:
        link = make_link(replace(cfg, code=code), use_gpu)
        for snr in snrs:
            rx = send_bits(link, tx, float(snr))
            ber = bitops.count_bit_errors_cpu(tx, rx) / len(tx)
            received = np.frombuffer(bitops.bits_to_bytes(rx), dtype=np.uint8).reshape(img.shape)
            panels[(code, float(snr))] = (received, ber)
            print(f"{snr:6.1f} dB  {code:<8} BER {ber:.2e}")
    title = f"{img.shape[1]}x{img.shape[0]} image over {cfg.mod.upper()}" + (", burst noise" if cfg.burst else "")
    stem = f"demo_image_{cfg.mod}{'_burst' if cfg.burst else ''}"
    return plot_image_grid(img, panels, codes, [float(s) for s in snrs], out_dir / f"{stem}.png", title)
