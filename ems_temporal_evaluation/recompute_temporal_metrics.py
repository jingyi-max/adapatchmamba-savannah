"""Recompute the later-period comparison from frozen predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = (
    "historical_unit_median", "xgboost_hurdle", "adapatchmamba",
    "single_head_mamba", "matched_dual_head_lstm",
)

def r2(y, pred):
    return 1 - np.sum((pred - y)**2) / np.sum((y - y.mean())**2)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("temporal_metrics.csv"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    data = root / "ems_mamba_data_t90_trainonly"
    split = json.loads((data / "split_indices.json").read_text())
    indices = np.asarray(split["test"])
    assert len(indices) == len(set(indices)) == 1192
    rates = np.load(data / "y_raw.npy", allow_pickle=False)[indices].astype(float)
    log_rates = np.log1p(rates)
    metadata = pd.read_csv(data / "meta.csv").set_index("idx")
    days = metadata.loc[indices, "delta_days"].to_numpy()
    manifest = json.loads((root / "ems_time_split_2023_2024" / "manifest.json").read_text())
    zero = rates == 0
    high = rates >= manifest["train_rate_p99_yd3_per_day"]
    assert int(zero.sum()) == 15 and int(high.sum()) == 42
    rows = []
    for name in MODELS:
        pred = pd.read_csv(root / "predictions" / f"{name}.csv")
        np.testing.assert_array_equal(pred.idx, indices)
        np.testing.assert_allclose(pred.truth_rate, rates, rtol=1e-6, atol=1e-6)
        z = pred.ensemble_log.to_numpy()
        cols = [col for col in pred.columns if col.startswith("log_seed_")]
        if cols:
            assert cols == ["log_seed_" + str(k) for k in (42, 123, 456, 789, 1024)]
            np.testing.assert_allclose(z, pred[cols].mean(axis=1), rtol=2e-6, atol=2e-7)
        native = np.expm1(z)
        assert np.isfinite(native).all()
        error = native - rates
        mae = np.abs(error)
        rows.append(dict(
            model=name, n=len(rates), transformed_r2=r2(log_rates, z),
            native_r2=r2(rates, native), mae_yd3_day=mae.mean(),
            rmse_yd3_day=np.sqrt(np.mean(error**2)), bias_yd3_day=error.mean(),
            volume_mae_yd3=np.abs(error * days).mean(), n_zero=int(zero.sum()),
            zero_mae_yd3_day=mae[zero].mean(), n_high=int(high.sum()),
            high_mae_yd3_day=mae[high].mean(), high_bias_yd3_day=error[high].mean(),
            high_underestimations=int((error[high] < 0).sum()),
            high_sse_share=np.sum(error[high]**2) / np.sum(error**2),
        ))
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.10g")

if __name__ == "__main__":
    main()
