"""Build a same-split comparison from completed ablation runs."""
import argparse
import csv
import json
from pathlib import Path

KEYS = ("r2", "r2_raw", "mae", "mae_zero", "mae_nonzero")


def test_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [(row["idx"], row["truth_rate"]) for row in csv.DictReader(stream)]


def summarize(run_dir):
    paths = sorted(run_dir.glob("*/result.json"))
    reports = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in paths}
    if "full" not in reports:
        raise ValueError("The run directory must include a completed full variant.")
    full = reports["full"]
    test_ids = test_rows(run_dir / "full" / "predictions.csv")
    full_by_seed = {row["seed"]: row["r2"] for row in full["all_seeds"]}
    rows = []
    for name, report in reports.items():
        for field in ("seeds", "split_counts", "epochs"):
            if report[field] != full[field]:
                raise ValueError(f"Inconsistent {field} for {name}")
        if test_rows(run_dir / name / "predictions.csv") != test_ids:
            raise ValueError(f"Test IDs or targets do not match for {name}")
        by_seed = {row["seed"]: row["r2"] for row in report["all_seeds"]}
        if by_seed.keys() != full_by_seed.keys() or by_seed.keys() != set(full["seeds"]):
            raise ValueError(f"Missing or unpaired seed results for {name}")
        result = report["ensemble"]
        mean_delta = sum(by_seed[s] - full_by_seed[s] for s in full["seeds"]) / len(by_seed)
        rows.append([
            name, len(by_seed), report["all_seeds"][0]["n_params"],
            report["all_seeds"][0]["n_params_trainable"], report["mean"]["r2"], report["std"]["r2"],
            mean_delta, result["r2"] - full["ensemble"]["r2"], *[result[k] for k in KEYS],
        ])
    with (run_dir / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "variant", "seeds", "params", "trainable_params", "mean_log_r2", "sd_log_r2",
            "paired_mean_log_r2_delta", "ensemble_log_r2_delta",
            *["ensemble_" + key for key in KEYS],
        ])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    summarize(args.run_dir)


if __name__ == "__main__":
    main()

