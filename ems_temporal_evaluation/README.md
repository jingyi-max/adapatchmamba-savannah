# Supplementary File S1. Later-period evaluation

The frozen inputs, partition audit, predictions and scripts reproduce the later-period comparison in the manuscript. All methods use the same 1,192 test indices. The five-seed methods average predictions on the transformed scale before back-transformation. The seven legacy figures and the original partition are documented separately in Supplementary File S2.

## Verify the results without training

Install NumPy and pandas. Run from this directory.

    python recompute_temporal_metrics.py --output temporal_metrics_recomputed.csv

The supplied temporal_metrics.csv is the output of this command. Error and bias columns labelled yd3_day are in yd³/day. Volume MAE is in yd³ per survey pair.

The graphical abstract is a data visualisation made with Matplotlib 3.8.4 from the same table.

    python plot_graphical_abstract.py --metrics temporal_metrics.csv --output Graphical_abstract.pdf

## Rebuild and train

The supplied derived arrays permit direct training. To rebuild them from the upstream tables, provide the unmodified 90-day mamba_data directory from Supplementary File S2, its frozen survey-pair table and the included daily feature table.

    python audit_ems_time_split.py mamba_data pairs_nonneg_cov20.csv
    python prepare_ems_train_scaled.py --data mamba_data --split ems_time_split_2023_2024 --pairs pairs_nonneg_cov20.csv --daily daily_env.csv --output ems_mamba_data_t90_rebuilt

Train with the archived Linux CUDA stack. The reported runs used Python 3.10.20, PyTorch 2.1.2+cu121, CUDA 12.1 and an RTX 3090. The CPU baseline used XGBoost 2.0.3. Specify a CUDA device available on your machine before invoking the neural runners.

    python training/run_ablation.py --data ems_mamba_data_t90_trainonly --output runs/ems_mamba --variants full no_zi --seeds 42 123 456 789 1024 --epochs 100 --device cuda
    python training/run_ems_matched_lstm.py --data ems_mamba_data_t90_trainonly --output runs/ems_lstm --variants lstm_matched --seeds 42 123 456 789 1024 --epochs 100 --device cuda
    python run_ems_baselines.py --data ems_mamba_data_t90_trainonly --output runs/ems_baselines --threads 4

The tables in this package use the frozen server outputs. Model checkpoints are unnecessary to recompute the tables.

## Public archives

Original data and archived evaluation: https://doi.org/10.5281/zenodo.24834554

Original model implementation: https://github.com/jingyi-max/adapatchmamba-savannah/tree/v1.0.1
