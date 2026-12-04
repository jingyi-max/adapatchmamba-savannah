"""Controlled A22 variants using the archived training loop and exact saved split."""
import argparse
import csv
from importlib import import_module
import json
import logging
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn

a22 = import_module("04i_A22_AdaPatchMamba_ZI_MoE")
VARIANTS = (
    "full", "no_norm", "no_patch", "single_expert", "uniform_gate", "zero_init",
    "no_gate_entropy", "no_zi", "no_film", "no_unit_embedding",
)
DEFAULT_SEEDS = (42, 123, 456, 789, 1024)


class IdentityNormalization(nn.Module):
    def forward(self, x, mask=None):
        return x


class DailyTokenizer(nn.Module):
    """Keep temporal tokens at daily resolution, with the same output width."""

    def __init__(self, n_env, d_model):
        super().__init__()
        self.projection = nn.Linear(n_env, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask, lengths):
        return self.norm(self.projection(x)), mask, lengths


class AblationModel(a22.SiltationModelAdaPatchMoE):
    variant = "full"

    def __init__(self, **kwargs):
        variant = self.variant
        if variant == "single_expert":
            kwargs["n_experts"] = 1
        kwargs["use_zi"] = variant != "no_zi"
        kwargs["use_static_film"] = variant != "no_film"
        super().__init__(**kwargs)
        if variant == "no_norm":
            self.backbone.revin = IdentityNormalization()
        if variant == "no_patch":
            self.backbone.tokenizer = DailyTokenizer(kwargs["n_env"], kwargs["d_model"])
        if variant in {"single_expert", "uniform_gate", "zero_init"}:
            self.backbone.init_gate_from_assignments = self.init_gate
        if variant in {"single_expert", "uniform_gate"}:
            self.backbone.gate.requires_grad_(False)
        if variant == "no_unit_embedding":
            with torch.no_grad():
                self.unit_emb.weight.zero_()
            self.unit_emb.requires_grad_(False)

    def init_gate(self, assignments):
        with torch.no_grad():
            self.backbone.gate.weight.zero_()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=a22.DATA_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide positive epochs and unique seeds.")
    if len(set(args.variants)) != len(args.variants):
        parser.error("Provide unique variants.")
    return args


def main():
    args = parse_args()
    if args.device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("This archived Mamba implementation requires the server's CUDA environment.")
    args.output.mkdir(parents=True, exist_ok=True)
    a22.DEVICE = args.device
    a22.N_EPOCHS = args.epochs
    a22.SiltationModelAdaPatchMoE = AblationModel
    train, val, test, info = a22.build_dataloaders(
        batch_size=a22.BATCH_SIZE, num_workers=0, data_dir=args.data
    )
    torch.manual_seed(42)
    assignments = a22.get_response_signature_assignments(
        train, a22.N_EXPERTS, info["n_env"], info["n_units"]
    )
    test_indices = test.dataset.indices
    truth = np.load(args.data / "y_raw.npy", allow_pickle=False)[test_indices]
    environment = {
        "python": platform.python_version(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
    }
    print(info, environment, flush=True)
    for variant in args.variants:
        run = args.output / variant
        run.mkdir(exist_ok=False)
        logger = logging.getLogger(variant)
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s %(message)s")
        for handler in (logging.StreamHandler(), logging.FileHandler(run / "training.log", encoding="utf-8")):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        AblationModel.variant = variant
        a22.LAMBDA_GATE_DIV = 0.0 if variant == "no_gate_entropy" else 0.05
        logger.info("variant=%s seeds=%s epochs=%s split=%s environment=%s",
                    variant, args.seeds, args.epochs, info["n_samples"], environment)
        seed_metrics, predictions = [], []
        start = time.perf_counter()
        for seed in args.seeds:
            metrics, state, prediction = a22.train_one(
                seed, train, val, test, info["n_units"], info["n_env"], assignments, logger
            )
            seed_metrics.append(metrics)
            predictions.append(prediction)
            torch.save(state, run / f"seed_{seed}.pt")
            logger.info("seed metrics=%s", metrics)
        ensemble = np.mean(predictions, axis=0)
        summary = {
            "variant": variant, "environment": environment, "seeds": args.seeds,
            "epochs": args.epochs, "split_counts": info["n_samples"],
            "runtime_seconds": time.perf_counter() - start, "all_seeds": seed_metrics,
            "mean": {key: float(np.mean([item[key] for item in seed_metrics]))
                     for key in seed_metrics[0] if key not in {"seed", "best_epoch"}},
            "std": {key: float(np.std([item[key] for item in seed_metrics]))
                    for key in seed_metrics[0] if key not in {"seed", "best_epoch"}},
            "ensemble": a22.compute_metrics(truth, ensemble, truth == 0),
        }
        with (run / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["idx", "truth_rate", "ensemble_log"] + [f"log_seed_{s}" for s in args.seeds])
            writer.writerows(zip(test_indices, truth, ensemble, *predictions))
        (run / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        logger.info("ensemble=%s", summary["ensemble"])


if __name__ == "__main__":
    main()

