"""Generate the report's analytical comparison of convex observation losses."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "ece1505-matplotlib"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    threshold = 1.5
    residual = np.linspace(-4.0, 4.0, 801)
    quadratic = 0.5 * residual**2
    absolute = np.abs(residual)
    huber = np.where(
        np.abs(residual) <= threshold,
        0.5 * residual**2,
        threshold * np.abs(residual) - 0.5 * threshold**2,
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )
    figure, axis = plt.subplots(figsize=(3.35, 2.05))
    axis.plot(residual, quadratic, color="#1f77b4", linewidth=1.4, label="Quadratic")
    axis.plot(residual, absolute, color="#d62728", linewidth=1.4, linestyle="--", label=r"$L_1$")
    axis.plot(residual, huber, color="#2ca02c", linewidth=1.4, linestyle="-.", label=rf"Huber ($\kappa={threshold:g}$)")
    axis.axvline(-threshold, color="0.65", linewidth=0.6, linestyle=":")
    axis.axvline(threshold, color="0.65", linewidth=0.6, linestyle=":")
    axis.set_xlim(-4.0, 4.0)
    axis.set_ylim(0.0, 8.4)
    axis.set_xlabel(r"Normalized residual $e$")
    axis.set_ylabel(r"Loss $\rho(e)$")
    axis.grid(True, linewidth=0.35, alpha=0.3)
    axis.legend(loc="upper center", ncol=3, frameon=False, fontsize=7)
    figure.tight_layout(pad=0.35)

    output = Path(__file__).with_name("loss_functions.pdf")
    figure.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
