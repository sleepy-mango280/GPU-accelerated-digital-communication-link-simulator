"""Plotting: BER vs Eb/N0 (log scale, simulated markers vs theory lines).

A simulated BER of 0 cannot be drawn on a log axis, so those points are left
out. A curve that stops early means "no errors seen in this many bits".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg") 
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


@dataclass
class Curve:
    label: str
    ebn0_db: np.ndarray
    ber: np.ndarray
    theory: bool = False
    color: int = 0  


def plot_ber(curves: list[Curve], path: Path, title: str = "BER vs Eb/N0") -> Path:
    """Save a semilog BER plot. Theory curves are lines, simulations are markers."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in curves:
        ber = np.asarray(c.ber, dtype=float)
        mask = ber > 0
        style = dict(linestyle="-", marker=None) if c.theory else dict(linestyle="--", marker="o")
        ax.semilogy(np.asarray(c.ebn0_db)[mask], ber[mask], label=c.label,
                    color=f"C{c.color}", **style)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_constellation(rx: np.ndarray, table: np.ndarray, path: Path, title: str) -> Path:
    # Received symbols as a cloud, ideal points on top labelled with their Gray bits.
    k = int(round(np.log2(len(table))))
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(rx.real, rx.imag, s=2, alpha=0.25, color="C0", label="received")
    ax.scatter(table.real, table.imag, s=40, color="C3", marker="x", label="ideal")
    for label, pt in enumerate(table):
        ax.annotate(format(label, f"0{k}b"), (pt.real, pt.imag), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, fontweight="bold")
    lim = 1.15 * max(np.abs(table.real).max(), np.abs(table.imag).max()) + 0.4
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_image_grid(original: np.ndarray, panels: dict, codes: list[str], snrs: list[float],
                    path: Path, title: str) -> Path:
    # Rows = codes, columns = SNRs; the first column is the original image.
    fig, axes = plt.subplots(len(codes), len(snrs) + 1, figsize=(1.9 * (len(snrs) + 1), 2.1 * len(codes)),
                             squeeze=False)
    for r, code in enumerate(codes):
        axes[r, 0].imshow(original, cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_title("original" if r == 0 else "", fontsize=9)
        axes[r, 0].set_ylabel(code, fontsize=10, fontweight="bold")
        for c, snr in enumerate(snrs, start=1):
            img, ber = panels[(code, snr)]
            axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_title(f"{snr:g} dB  BER {ber:.1e}" if ber else f"{snr:g} dB  no errors", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
