# AdaPatchMamba for Savannah Harbor

Code accompanying the retrospective study of intersurvey shoaling rates. This repository includes the main model, the matched component-ablation runner and CPU scripts to audit frozen outputs and regenerate the manuscript figures.

## Dataset

The processed inputs and frozen numerical results are publicly available on [Zenodo](https://doi.org/10.5281/zenodo.24651380). The [original data release](https://doi.org/10.5281/zenodo.24651381) contains the processed input archive used to reproduce the article results.

Extract savannah_shoaling_data_v1.0.0.zip at the repository root. It should create mamba_data/, evidence/ and runs/ next to training/. See README_DATA.md and DATA_DICTIONARY.md in the downloaded archive. The data folders are ignored by Git.

## Audit the reported results

Run from the repository root with Python 3.10 or later:

    python -m pip install -r requirements-audit.txt
    python audit_and_plot.py --json-out reproduced_audit.json --figures reproduced_figures
    python build_full_paper_figures.py --figures reproduced_figures --metrics reproduced_historical_metrics.json
    python verify_formal_ablation.py

The figure script copies the manuscript version of Figure 1 from figure_assets/fig_oe_architecture.pdf to the requested output directory. The remaining figure outputs use the frozen records.

The historical AdaPatchMamba ensemble yields a transformed-scale R² of about 0.6960. The full model in the matched ablation yields about 0.6757. The verifier recomputes the fixed test sets and scores from the archived prediction arrays without model checkpoints.

## Retrain the matched experiment

Use a compatible Linux NVIDIA CUDA environment. See requirements-server.in and training-environment-reference.txt. The reference describes the original server and wheel builds. With the dataset extracted and working GPU libraries installed, run:

    python -u training/run_ablation.py --data mamba_data --output runs/rerun --seeds 42 123 456 789 1024 --epochs 100
    python summarize_ablation.py runs/rerun

Use a fresh output directory. Exact GPU rerun scores may depend on runtime and kernels. The archived benchmark tables can be audited from the frozen predictions in the dataset.
