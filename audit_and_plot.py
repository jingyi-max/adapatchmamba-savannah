"""Recompute A22 from the frozen archive and generate quantitative manuscript figures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def r2(truth, prediction):
    return 1 - np.sum((truth - prediction) ** 2) / np.sum((truth - truth.mean()) ** 2)


def audit(data, results):
    with (data / "meta.csv").open(encoding="utf-8-sig", newline="") as stream:
        meta = sorted(csv.DictReader(stream), key=lambda row: int(row["idx"]))
    splits = load_json(data / "split_indices.json")
    rates = np.load(data / "y_raw.npy", allow_pickle=False).astype(float)
    targets = np.load(data / "y.npy", allow_pickle=False)
    lengths = np.load(data / "L_seq.npy", allow_pickle=False)
    volumes = np.array([float(row["delta_va_p0"]) for row in meta])
    days = np.array([int(row["delta_days"]) for row in meta])
    assert len(meta) == len(rates) == len(targets) == len(lengths)
    assert [int(row["idx"]) for row in meta] == list(range(len(meta)))
    assert sorted(sum(splits.values(), [])) == list(range(len(meta)))
    np.testing.assert_allclose(rates, volumes / np.maximum(days, 1), rtol=1e-6)
    np.testing.assert_allclose(targets, np.log1p(rates), rtol=1e-6)
    effective = {
        name: np.asarray([i for i in indices if lengths[i] > 0])
        for name, indices in splits.items()
    }
    test = effective["test"]
    record = load_json(results / "A22_AdaPatchMamba_ZI_MoE.json")
    truth = rates[test]
    np.testing.assert_array_equal(truth, record["test_truths"])
    units = sorted({row["r_q_name"] for row in meta})
    unit_index = {unit: i for i, unit in enumerate(units)}
    np.testing.assert_array_equal(
        [unit_index[meta[i]["r_q_name"]] for i in test], record["test_unit_ids"]
    )
    pred_log = np.array(record["test_predictions"])
    np.testing.assert_allclose(
        pred_log, np.mean(record["seed_predictions_per_seed"], axis=0), atol=2e-6
    )
    pred = np.expm1(np.maximum(pred_log, 0))
    error = pred - truth
    squared_error = error ** 2
    zero = truth == 0
    tail = truth >= np.quantile(truth, 0.99)
    short = days[test] <= 3
    last_train = {}
    for i in effective["train"]:
        row = meta[i]
        key = row["r_q_name"]
        last_train[key] = max(last_train.get(key, ""), row["survey_date"])
    backwards = [
        meta[i]["r_q_name"] for i in test
        if meta[i]["survey_date"] < last_train[meta[i]["r_q_name"]]
    ]
    report = {
        "archive_n": len(meta),
        "reach_count": len({row["reach_id"] for row in meta}),
        "unit_count": len(units),
        "date_range": [min(row["survey_date"] for row in meta), max(row["survey_date"] for row in meta)],
        "effective_splits": {
            key: {"n": len(idx), "zero_n": int(np.sum(rates[idx] == 0))}
            for key, idx in effective.items()
        },
        "backwards_test_n": len(backwards),
        "backwards_unit_n": len(set(backwards)),
        "r2_log": r2(np.log1p(truth), pred_log),
        "r2_rate": r2(truth, pred),
        "mae_rate": np.abs(error).mean(),
        "mae_zero_rate": np.abs(error[zero]).mean(),
        "mae_positive_rate": np.abs(error[~zero]).mean(),
        "mean_signed_error": error.mean(),
        "tail_n": int(tail.sum()),
        "tail_truth_mean": truth[tail].mean(),
        "tail_prediction_mean": pred[tail].mean(),
        "tail_squared_error_share": squared_error[tail].sum() / squared_error.sum(),
        "short_interval_n": int(short.sum()),
        "short_interval_squared_error_share": squared_error[short].sum() / squared_error.sum(),
        "r2_volume_reconstructed": r2(volumes[test], pred * days[test]),
        "mae_volume_reconstructed": np.abs(volumes[test] - pred * days[test]).mean(),
    }
    for key, archived_key in (
        ("r2_log", "r2"), ("r2_rate", "r2_raw"), ("mae_rate", "mae"),
        ("mae_zero_rate", "mae_zero"), ("mae_positive_rate", "mae_nonzero"),
    ):
        np.testing.assert_allclose(report[key], record["ensemble"][archived_key], rtol=1e-5)
    return report, rates[lengths > 0], truth, pred, days[test]


def plot(figures, rates, truth, pred, test_days):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0), layout="constrained")
    positive = rates[rates > 0]
    axes[0].hist(positive, bins=np.geomspace(positive.min(), positive.max(), 36),
                 color="#246488", edgecolor="white", linewidth=0.3)
    axes[0].set(xscale="log", yscale="log",
                xlabel=r"Positive observed rate ($\mathrm{yd}^{3}/\mathrm{day}$)", ylabel="Samples",
                title="(a) Positive observations")
    axes[1].hist(np.log1p(rates), bins=np.linspace(0, np.log1p(rates.max()), 42),
                 color="#246488", edgecolor="white", linewidth=0.3)
    axes[1].set(xlabel="log(1 + numerical rate)", ylabel="Samples",
                title=f"(b) All observations ({np.sum(rates == 0):,} zeros)")
    fig.savefig(figures / "fig_audit_data.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    short = test_days <= 3
    for idx, label, color in [(~short, ">3 days", "#246488"), (short, "1–3 days", "#b44732")]:
        axes[0].scatter(np.log1p(truth[idx]), np.log1p(pred[idx]), s=12,
                        color=color, alpha=0.65, linewidths=0, label=label)
    domain = [0, np.log1p(max(truth.max(), pred.max()))]
    axes[0].plot(domain, domain, color="#383838", linestyle="--", linewidth=0.8)
    axes[0].set(xlabel="Observed log(1 + rate)", ylabel="Estimated log(1 + rate)",
                title="(a) AdaPatchMamba held-out estimates")
    axes[0].legend(loc="upper left", frameon=False)
    order = np.argsort(-truth, kind="stable")
    error2 = (truth[order] - pred[order]) ** 2
    share = np.r_[0, np.cumsum(error2) / error2.sum()]
    axes[1].plot(100 * np.arange(len(share)) / len(truth), 100 * share, color="#246488")
    axes[1].set(xlabel="Test records, ordered by observed rate (%)",
                ylabel="Cumulative squared rate error (%)", title="(b) Error concentration",
                xlim=(0, 100), ylim=(0, 102))
    fig.savefig(figures / "fig_audit_errors.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "mamba_data")
    parser.add_argument("--results", type=Path, default=ROOT / "evidence" / "results_v2")
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report, rates, truth, prediction, days = audit(args.data, args.results)
    rendered = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    if args.figures:
        plot(args.figures, rates, truth, prediction, days)
    print(rendered)


if __name__ == "__main__":
    main()

