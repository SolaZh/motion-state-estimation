"""Replot saved experiment results without simulating or solving estimators.

Run from the project root: python -m src.saved_result_figures
Outputs go into a separate directory so the published figures remain intact.
"""

from pathlib import Path
import argparse

import pandas as pd

from report.refinement_checks import decomposition, sensitivity
from src.plotting import configure_plot_style, plot_rmse_comparison
from src.report_figures import main as report_figures


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "figures" / "reproduced_from_saved_results",
        help="Destination for regenerated PDFs; existing files may be overwritten.",
    )
    args = parser.parse_args()
    preliminary = ROOT / "results" / "preliminary"
    formal = ROOT / "results" / "formal"
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    configure_plot_style()
    metrics = pd.read_csv(preliminary / "metrics.csv")
    plot_rmse_comparison(metrics, output / "rmse_comparison.pdf")
    report_figures(formal, output)
    sensitivity(formal, output)
    decomposition(formal, output)
    print(f"Saved five PDFs to {output.resolve()}")
    print("Four show saved experiment results; report_losses.pdf is theoretical.")


if __name__ == "__main__":
    main()
