"""Plotting: BER vs Eb/N0 (log scale, simulated markers vs theory lines).

A simulated BER of 0 cannot be drawn on a log axis, so those points are left
out. A curve that stops early means "no errors seen in this many bits".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


@dataclass
class Curve:
    label: str
    ebn0_db: np.ndarray
    ber: np.ndarray
    theory: bool = False
    color: int = 0  # matplotlib cycle index; give a theory curve its simulation's color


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
