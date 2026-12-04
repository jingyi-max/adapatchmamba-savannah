"""Plot the two primary error-scale comparisons from temporal_metrics.csv."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.metrics).set_index("model")
    order = ["historical_unit_median", "xgboost_hurdle", "adapatchmamba",
             "single_head_mamba", "matched_dual_head_lstm"]
    names = ["Historical unit median", "Two-stage XGBoost", "AdaPatchMamba",
             "Single-head Mamba", "Matched dual-head LSTM"]
    colors = ["#255773", "#3a7892", "#ac502c", "#879ba4", "#879ba4"]
    table = table.loc[order]

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "font.size": 11, "text.color": "#172e3b"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.15),
                                     gridspec_kw={"width_ratios": [1.08, 1]})
    fig.subplots_adjust(left=.245, right=.96, top=.68, bottom=.23, wspace=.31)
    fig.text(.07, .90, "Evaluating navigation-channel shoaling models",
             fontsize=22, fontweight="bold")
    fig.text(.07, .827, "Savannah Harbor   |   1,192 survey pairs in the 2024–2026 test period",
             fontsize=14, color="#3c5867")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde6ea", linewidth=.8)
        ax.tick_params(axis="both", length=0, labelsize=13, colors="#304b5a")
        for spine in ax.spines.values():
            spine.set_visible(False)

    left.barh(range(5), table.mae_yd3_day, color=colors, height=.54)
    left.set_yticks(range(5), names)
    left.invert_yaxis()
    left.set_xlim(0, 1740)
    left.set_xticks([0, 500, 1000, 1500], ["0", "500", "1,000", "1,500"])
    left.set_title("Native-rate MAE (yd³/day)", loc="left", fontweight="bold", pad=10)
    for y, v in enumerate(table.mae_yd3_day):
        left.text(v+25, y, f"{v:,.0f}", va="center", fontsize=13)

    vals = table.transformed_r2
    right.barh(range(5), vals, color=colors, height=.54)
    right.set_yticks(range(5), [])
    right.invert_yaxis()
    right.set_xlim(-1.44, .42)
    right.set_xticks([-1.3, -.9, -.5, 0], ["−1.3", "−0.9", "−0.5", "0"])
    right.axvline(0, color="#435a66", linewidth=.8)
    right.set_title("Transformed-rate R²", loc="left", fontweight="bold", pad=10)
    for y, v in enumerate(vals):
        if v < -.5:
            right.text(v+.06, y, f"{v:.3f}", color="white", va="center", fontsize=13)
        else:
            right.text(max(v, 0)+.04, y, f"{v:.3f}", va="center", fontsize=13)

    fig.text(.07, .062, "Lowest native-rate MAE: historical median   |   Highest transformed-rate R²: XGBoost",
             fontsize=13, color="#3c5867")
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    main()
