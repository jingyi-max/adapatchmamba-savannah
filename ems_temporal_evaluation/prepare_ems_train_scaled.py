"""Build the frozen EMS 90-day input bundle from upstream feature tables."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


DATES = ["prev_survey_date", "survey_date"]
PAIR_KEYS = [
    "r_q_name", *DATES, "prev_survey_type", "survey_type", "delta_va_p0",
    "delta_days", "coverage", "prev_coverage",
]
EXPECTED_COUNTS = {"train": 4029, "val": 593, "test": 1192}
COPY_FILES = ["feature_names.json", "meta.csv", "L_seq.npy", "M_env.npy", "y.npy", "y_raw.npy"]


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def load_static(meta, pairs_path, features):
    pairs = pd.read_csv(pairs_path, parse_dates=DATES, encoding="utf-8-sig")
    require(len(pairs) == len(meta), "Pair table size differs from the 90-day archive.")
    rows = meta[["idx", *PAIR_KEYS]].merge(
        pairs[[*PAIR_KEYS, *features]], on=PAIR_KEYS, how="left", sort=False,
        validate="one_to_one", indicator=True,
    )
    require(rows["_merge"].eq("both").all(), "Some pairs do not match archive metadata.")
    require(np.array_equal(rows["idx"], meta["idx"]), "Pair merge changed archive row order.")
    raw = rows[features].fillna(0).to_numpy(dtype=np.float32, copy=True)
    volume = np.array([name.startswith("prev_va_") for name in features])
    require(volume.sum() == 14, "Expected 14 previous survey volume features.")
    require((raw[:, volume] > -1).all(), "Invalid previous survey volume for log1p.")
    raw[:, volume] = np.log1p(raw[:, volume])
    require(np.isfinite(raw).all(), "Nonfinite static feature.")
    return raw


def load_environment(meta, daily_path, features, lengths, archived_mask):
    daily = pd.read_csv(daily_path, parse_dates=["date"], encoding="utf-8-sig")
    daily = daily.sort_values("date")
    require(daily["date"].notna().all() and daily["date"].is_unique,
            "Daily data must have one valid timestamp per row.")
    masks = daily[[f"mask_{name}" for name in features]].to_numpy()
    require(np.isin(masks, [0, 1]).all(), "Daily feature masks must be binary.")
    values = daily[features].to_numpy(dtype=np.float32)
    require(np.isfinite(values[masks == 0]).all(), "Nonfinite value at a valid daily position.")

    days = daily["date"].to_numpy()
    starts = np.searchsorted(days, meta[DATES[0]])
    stops = np.searchsorted(days, meta[DATES[1]])
    width = archived_mask.shape[1]
    require(np.array_equal(np.minimum(stops - starts, width), lengths),
            "Daily data do not reproduce the archive's 90-day window lengths.")
    valid = archived_mask == 0
    raw = np.zeros(archived_mask.shape, dtype=np.float32)
    for i, (stop, length) in enumerate(zip(stops, lengths)):
        window = slice(stop - length, stop)
        require(np.array_equal(masks[window], archived_mask[i, :length]),
                f"Daily masks differ from the archive at idx={i}.")
        raw[i, :length] = np.where(valid[i, :length], values[window], 0)
    return raw, valid


def verify_against_archive(data, env, static, valid, old_scaler):
    env_reference = np.load(data / "X_env.npy", allow_pickle=False)
    static_reference = np.load(data / "X_static.npy", allow_pickle=False)
    old_env = (env - np.array(old_scaler["env_means"])) / np.array(old_scaler["env_stds"])
    old_static = (static - np.array(old_scaler["static_means"])) / np.array(old_scaler["static_stds"])
    env_error = float(np.max(np.abs(old_env[valid] - env_reference[valid])))
    static_error = float(np.max(np.abs(old_static - static_reference)))
    require(env_error <= 2e-5 and static_error <= 2e-5,
            f"Raw sources do not reproduce archived features: env={env_error}, static={static_error}")
    return {"env_max_abs_error": env_error, "static_max_abs_error": static_error}


def fit_scalers(env, static, valid, train):
    train_env = env[train]
    train_valid = valid[train]
    channels = [train_env[:, :, j][train_valid[:, :, j]].astype(np.float64)
                for j in range(env.shape[2])]
    require(all(len(channel) for channel in channels), "An environment channel has no training data.")
    means = np.array([channel.mean() for channel in channels])
    stds = np.array([channel.std() for channel in channels])
    static_train = static[train].astype(np.float64)
    return means, np.where(stds < 1e-8, 1, stds), static_train.mean(axis=0), np.where(
        static_train.std(axis=0) < 1e-8, 1, static_train.std(axis=0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "split", "pairs", "daily", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.resolve().is_relative_to(args.data.resolve()),
            "Choose an output directory outside the input archive.")
    require(not args.output.exists(), f"Output already exists: {args.output}")

    freeze = read_json(args.split / "manifest.json")
    for name in ("meta.csv", "L_seq.npy", "y_raw.npy", "pairs"):
        path = args.pairs if name == "pairs" else args.data / name
        require(digest(path) == freeze["sha256"][name], f"Freeze manifest hash mismatch: {path}")

    meta = pd.read_csv(args.data / "meta.csv", parse_dates=DATES, encoding="utf-8-sig")
    lengths = np.load(args.data / "L_seq.npy", allow_pickle=False)
    mask = np.load(args.data / "M_env.npy", allow_pickle=False)
    require(len(meta) == 5957 and np.array_equal(meta["idx"], np.arange(len(meta))),
            "The archive must retain all 5957 metadata rows in original order.")
    require(lengths.shape == (5957,) and mask.shape == (5957, 90, 11), "Unexpected array dimensions.")
    require(np.isin(mask, [0, 1]).all() and (mask[np.arange(90)[None, :] >= lengths[:, None]] == 1).all(),
            "Archive mask has nonbinary entries or unmasked padding.")
    split_path = args.split / "split_indices.json"
    split = read_json(split_path)
    val_start = pd.Timestamp(freeze["validation_start"])
    test_start = pd.Timestamp(freeze["test_start"])
    require((val_start, test_start) == (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")),
            "Unexpected frozen date boundaries.")
    start, end = (meta[column] for column in DATES)
    groups = {"train": end < val_start, "val": (start >= val_start) & (end < test_start),
              "test": start >= test_start}
    for name, selects in groups.items():
        expected = np.flatnonzero((lengths > 0) & selects.to_numpy()).tolist()
        require(split[name] == expected and len(expected) == EXPECTED_COUNTS[name],
                f"Frozen {name} indices differ from the expected chronological selection.")

    features = read_json(args.data / "feature_names.json")
    old_scaler = read_json(args.data / "scaler_params.json")
    env_names, static_names = (features[key] for key in ("env_features", "static_features"))
    require(len(env_names) == 11 and len(static_names) == 19 and
            old_scaler["env_features"] == env_names and old_scaler["static_features"] == static_names,
            "Feature order differs from the archive scaler.")
    env, valid = load_environment(meta, args.daily, env_names, lengths, mask)
    static = load_static(meta, args.pairs, static_names)
    audit = verify_against_archive(args.data, env, static, valid, old_scaler)
    train = np.asarray(split["train"])
    mean, std, static_mean, static_std = fit_scalers(env, static, valid, train)
    x_env = np.where(valid, (env - mean) / std, 0).astype(np.float32)
    x_static = ((static - static_mean) / static_std).astype(np.float32)
    require(np.isfinite(x_env).all() and np.isfinite(x_static).all(), "Nonfinite standardized feature.")

    require(args.output.parent.is_dir(), "Output parent directory must exist.")
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".ems_build_") as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        for name in COPY_FILES:
            shutil.copyfile(args.data / name, staged / name)
        shutil.copyfile(split_path, staged / "split_indices.json")
        np.save(staged / "X_env.npy", x_env, allow_pickle=False)
        np.save(staged / "X_static.npy", x_static, allow_pickle=False)
        write_json(staged / "scaler_params.json", {
            "fit_split": "train", "n_train": len(train), "env_features": env_names,
            "static_features": static_names, "env_means": mean.tolist(), "env_stds": std.tolist(),
            "static_means": static_mean.tolist(), "static_stds": static_std.tolist(),
        })
        write_json(staged / "preparation_manifest.json", {
            "counts": EXPECTED_COUNTS, "source_comparison": audit,
            "source_sha256": {"daily_env.csv": digest(args.daily), "pair_table": digest(args.pairs),
                              "freeze_manifest": digest(args.split / "manifest.json"),
                              "split_indices": digest(split_path)},
            "output_sha256": {path.name: digest(path) for path in sorted(staged.iterdir())},
        })
        require(not args.output.exists(), f"Output already exists: {args.output}")
        staged.rename(args.output)

    print(f"Archive reconstruction max abs error: env={audit['env_max_abs_error']:.3g}, "
          f"static={audit['static_max_abs_error']:.3g}")
    print(f"Frozen splits: {EXPECTED_COUNTS}")
    print(f"TRAIN_ONLY_SCALING_OK: {args.output}")


if __name__ == "__main__":
    main()
