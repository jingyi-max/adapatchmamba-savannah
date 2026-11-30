import csv, json
from pathlib import Path
import numpy as np

bundle = Path(__file__).resolve().parent
run = bundle / 'runs/a22_modules_v1'

variants = (
    "full", "no_norm", "no_patch", "single_expert", "uniform_gate",
    "zero_init", "no_gate_entropy", "no_zi", "no_film", "no_unit_embedding",
)
seeds = [42, 123, 456, 789, 1024]
archive = bundle / "mamba_data"
idx = json.loads((archive/"split_indices.json").read_text(encoding="utf-8"))
lengths = np.load(archive/"L_seq.npy")
y = np.load(archive/"y_raw.npy")
test_ids = [i for i in idx["test"] if lengths[i] > 0]
summary = {r["variant"]: r for r in csv.DictReader((run/"ablation_summary.csv").open(encoding="utf-8"))}
assert set(summary) == set(variants) and len(test_ids) == 1005
def metrics(z, truth):
    transformed = np.log1p(truth)
    rate = np.expm1(np.maximum(z, 0.0))
    err = np.abs(rate-truth)
    r2 = lambda a,b: 1 - np.sum((a-b)**2)/np.sum((a-a.mean())**2)
    return dict(r2=r2(transformed,z), r2_raw=r2(truth, rate), mae=err.mean(), mae_zero=err[truth==0].mean(), mae_nonzero=err[truth>0].mean())
full_scores = None
for variant in variants:
    dest = run / variant
    meta = json.loads((dest/"result.json").read_text(encoding="utf-8"))
    assert meta["seeds"] == seeds and meta["epochs"] == 100
    assert meta["split_counts"] == {"train":4086,"val":829,"test":1005}
    assert meta["environment"] == {"python":"3.10.20","torch":"2.1.2+cu121","torch_cuda":"12.1","gpu":"NVIDIA GeForce RTX 3090"}
    preds = np.genfromtxt(dest/"predictions.csv",delimiter=",",names=True,dtype=np.float32)
    assert preds["idx"].astype(int).tolist() == test_ids
    np.testing.assert_array_equal(preds["truth_rate"],y[test_ids])
    assert all(np.isfinite(preds[k]).all() for k in preds.dtype.names)
    z = np.stack([preds[f"log_seed_{s}"] for s in seeds])
    np.testing.assert_allclose(z.mean(axis=0),preds["ensemble_log"],rtol=2e-6,atol=2e-6)
    scores = []
    for seed_record, row, seed in zip(meta["all_seeds"],z,seeds,strict=True):
        assert seed_record["seed"] == seed and 1 <= seed_record["best_epoch"] <= 100
        for key,value in metrics(row,preds["truth_rate"]).items():
            np.testing.assert_allclose(value,seed_record[key],rtol=4e-6,atol=5e-7)
        scores.append(seed_record["r2"])
    for key,value in metrics(preds["ensemble_log"],preds["truth_rate"]).items():
        np.testing.assert_allclose(value,meta["ensemble"][key],rtol=4e-6,atol=5e-7)
        assert float(summary[variant][f"ensemble_{key}"]) == meta["ensemble"][key]
    if full_scores is None:
        full_scores = np.array(scores)
    np.testing.assert_allclose(float(summary[variant]["paired_mean_log_r2_delta"]),np.mean(np.array(scores)-full_scores),atol=1e-14)
    np.testing.assert_allclose(float(summary[variant]["mean_log_r2"]),np.mean(scores),atol=1e-14)
    np.testing.assert_allclose(float(summary[variant]["sd_log_r2"]),np.std(scores),atol=1e-14)
print("Verified exact frozen test IDs and truths and all 50 seed and 10 ensemble metrics.")
