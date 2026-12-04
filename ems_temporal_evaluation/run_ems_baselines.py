"""Fit fixed EMS baselines and export predictions aligned to archive row indices."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor


SEEDS = (42, 123, 456, 789, 1024)
COUNTS = {"train": 4029, "val": 593, "test": 1192}


def summarize_environment(env, mask, lengths, indices):
    summary = np.zeros((len(indices), env.shape[2] * 7), dtype=np.float32)
    for row, idx in enumerate(indices):
        length = lengths[idx]
        for channel in range(env.shape[2]):
            values = env[idx, :length, channel][mask[idx, :length, channel] == 0]
            if values.size:
                p10, p90 = np.percentile(values, [10, 90])
                offset = channel * 7
                summary[row, offset:offset + 7] = (
                    values.mean(), values.std(), values.max(), values.min(),
                    p90, p10, (values > p90).sum(),
                )
    return summary


def fit_predict(x_train, y_train, x_test, seed, threads):
    common = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  random_state=seed, n_jobs=threads, tree_method="hist")
    zero = y_train == 0
    classifier = XGBClassifier(n_estimators=300, max_depth=5, eval_metric="logloss", **common)
    regressor = XGBRegressor(n_estimators=500, max_depth=6, objective="reg:squarederror", **common)
    classifier.fit(x_train, zero.astype(int))
    regressor.fit(x_train[~zero], np.log1p(y_train[~zero]))
    return (1 - classifier.predict_proba(x_test)[:, 1]) * np.maximum(regressor.predict(x_test), 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists():
        parser.error("Provide positive threads and a new output directory.")
    scaler = json.loads((args.data / "scaler_params.json").read_text(encoding="utf-8"))
    splits = json.loads((args.data / "split_indices.json").read_text(encoding="utf-8"))
    if scaler.get("fit_split") != "train" or {key: len(splits[key]) for key in COUNTS} != COUNTS:
        parser.error("Expected the EMS train-only scaling bundle and formal split counts.")
    train = np.array(splits["train"])
    test = np.array(splits["test"])
    if len(set(np.concatenate([splits[key] for key in COUNTS]))) != sum(COUNTS.values()):
        parser.error("The formal splits must be disjoint and contain unique indices.")

    env = np.load(args.data / "X_env.npy", allow_pickle=False)
    mask = np.load(args.data / "M_env.npy", allow_pickle=False)
    lengths = np.load(args.data / "L_seq.npy", allow_pickle=False)
    static = np.load(args.data / "X_static.npy", allow_pickle=False)
    rates = np.load(args.data / "y_raw.npy", allow_pickle=False)
    units = pd.read_csv(args.data / "meta.csv", encoding="utf-8-sig", usecols=["idx", "r_q_name"])
    if not np.array_equal(units["idx"], np.arange(len(rates))) or np.any(lengths[np.r_[train, test]] <= 0):
        parser.error("Expected aligned archive rows and nonempty windows.")
    train_rates = pd.Series(rates[train]).groupby(units["r_q_name"].to_numpy()[train]).median()
    mapped = units["r_q_name"].iloc[test].map(train_rates)
    if mapped.isna().any():
        parser.error("Each test unit needs a training-period median.")

    selected = np.r_[train, test]
    summary = summarize_environment(env, mask, lengths, selected)
    features = np.concatenate([summary, static[selected]], axis=1)
    x_train, x_test = features[:len(train)], features[len(train):]
    fits = []
    for seed in SEEDS:
        fits.append(fit_predict(x_train, rates[train], x_test, seed, args.threads))
        print(f"Completed XGBoost hurdle seed {seed}", flush=True)
    ensemble = np.mean(fits, axis=0)
    if not np.isfinite(fits).all() or not np.isfinite(np.expm1(ensemble)).all():
        raise SystemExit("Baseline generated nonfinite predictions.")

    base = pd.DataFrame({"idx": test, "truth_rate": rates[test]})
    median = base.assign(ensemble_log=np.log1p(mapped.to_numpy()), predicted_rate=mapped.to_numpy())
    xgb = base.assign(ensemble_log=ensemble, predicted_rate=np.expm1(ensemble),
                      **{f"log_seed_{seed}": values for seed, values in zip(SEEDS, fits)})
    args.output.mkdir(parents=True, exist_ok=False)
    median.to_csv(args.output / "unit_median_predictions.csv", index=False)
    xgb.to_csv(args.output / "xgb_hurdle_predictions.csv", index=False)
    print(f"BASELINES_OK: {len(test)} predictions per baseline in {args.output}")


if __name__ == "__main__":
    main()
