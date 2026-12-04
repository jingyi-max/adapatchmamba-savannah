"""
步骤 D-3 v2:双重分层时间切分
==================================================================================
相对 v1 的改动:
  1. DATA_DIR 不再硬编码,可通过环境变量 MAMBA_DATA_DIR 或 build_dataloaders(data_dir=...) 覆盖
  2. 增加 --data_dir 命令行参数,方便对不同的预处理变体 (90/180/365 天) 切分
  3. build_dataloaders 增加 drop_short_seq 参数,可在 loader 层再次保险剔除 L=0 样本
"""

import json
import sys
import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# 默认目录可以被环境变量覆盖
DEFAULT_DATA_DIR = Path(os.environ.get(
    'MAMBA_DATA_DIR', str(Path(__file__).resolve().parents[1] / 'mamba_data')))

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
MIN_SUBSET_FOR_VAL = 4
MIN_SUBSET_FOR_TEST = 2


def split_by_unit_zero_time(meta: pd.DataFrame, y_raw: np.ndarray):
    meta = meta.copy()
    meta['survey_date'] = pd.to_datetime(meta['survey_date'])
    meta['is_zero'] = (y_raw[meta['idx'].values] == 0)
    meta['split'] = 'train'

    n_total = 0; n_full = 0; n_only_train = 0
    for (unit, is_zero_flag), grp in meta.groupby(['r_q_name', 'is_zero']):
        n_total += 1
        n = len(grp)
        sorted_grp = grp.sort_values('survey_date')
        if n < MIN_SUBSET_FOR_TEST:
            meta.loc[sorted_grp.index, 'split'] = 'train'
            n_only_train += 1
            continue
        n_train = max(1, int(n * TRAIN_RATIO))
        n_val = max(1, int(n * VAL_RATIO)) if n >= MIN_SUBSET_FOR_VAL else 0
        n_train = min(n_train, n - 1)
        train_idx = sorted_grp.iloc[:n_train].index
        val_idx = sorted_grp.iloc[n_train:n_train + n_val].index
        test_idx = sorted_grp.iloc[n_train + n_val:].index
        meta.loc[train_idx, 'split'] = 'train'
        if len(val_idx): meta.loc[val_idx, 'split'] = 'val'
        if len(test_idx): meta.loc[test_idx, 'split'] = 'test'
        if len(val_idx) > 0 and len(test_idx) > 0: n_full += 1

    print(f"  子组(r_q_name × 0/非0) total={n_total}, full={n_full}, only_train={n_only_train}")
    return meta


def write_stats(meta, y_raw):
    S = ["=" * 70, "D-3 v2 切分统计", "=" * 70, f"\n总样本: {len(meta)}"]
    for sp in ['train', 'val', 'test']:
        sub = meta[meta['split'] == sp]
        y_sub = y_raw[sub['idx'].values]
        z = (y_sub == 0).mean() * 100
        S.append(f"\n--- {sp.upper()} --- n={len(sub)}, zero={z:.2f}%, "
                 f"units={sub['r_q_name'].nunique()}/{meta['r_q_name'].nunique()}")
    return '\n'.join(S)


def make_split(data_dir):
    data_dir = Path(data_dir)
    meta = pd.read_csv(data_dir / 'meta.csv', encoding='utf-8-sig')
    y_raw = np.load(data_dir / 'y_raw.npy')
    print(f"\n[载入] meta: {len(meta)}, y_raw: {len(y_raw)}, "
          f"零值率: {(y_raw == 0).mean()*100:.2f}%")
    meta_split = split_by_unit_zero_time(meta, y_raw)
    splits = {}
    for sp in ['train', 'val', 'test']:
        idxs = meta_split[meta_split['split'] == sp]['idx'].tolist()
        splits[sp] = idxs
        print(f"  {sp}: {len(idxs)}")
    with open(data_dir / 'split_indices.json', 'w') as f:
        json.dump(splits, f, indent=2)
    (data_dir / 'split_stats.txt').write_text(
        write_stats(meta_split, y_raw), encoding='utf-8')
    print(f"\n[OK] {data_dir}/split_indices.json")


# =============================================================
# PyTorch Dataset & DataLoader
# =============================================================
def build_dataloaders(batch_size=32, num_workers=2, data_dir=None,
                       collapse_feat_mask=True, drop_short_seq=True):
    """构造 dataloaders。
    drop_short_seq=True 时,会把 L_seq<=0 的样本从所有 split 里剔除(保险)。
    data_dir 可以传字符串或 Path。
    """
    import torch
    from torch.utils.data import Dataset, DataLoader

    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR
    data_dir = Path(data_dir)

    X_env = np.load(data_dir / 'X_env.npy')
    M_env = np.load(data_dir / 'M_env.npy')
    L_seq = np.load(data_dir / 'L_seq.npy')
    X_static = np.load(data_dir / 'X_static.npy')
    y = np.load(data_dir / 'y.npy')
    y_raw = np.load(data_dir / 'y_raw.npy')
    meta = pd.read_csv(data_dir / 'meta.csv', encoding='utf-8-sig')
    with open(data_dir / 'split_indices.json') as f:
        splits = json.load(f)

    # 如果不存在 split,临时生成
    if not (data_dir / 'split_indices.json').exists():
        print("split_indices.json 不存在,临时生成...")
        make_split(data_dir)
        with open(data_dir / 'split_indices.json') as f:
            splits = json.load(f)

    unit_list = sorted(meta['r_q_name'].unique())
    unit_to_id = {u: i for i, u in enumerate(unit_list)}
    meta['unit_id'] = meta['r_q_name'].map(unit_to_id)

    if collapse_feat_mask:
        time_valid = np.zeros((len(X_env), X_env.shape[1]), dtype=np.float32)
        for i in range(len(X_env)):
            L = L_seq[i]
            if L > 0:
                feat_all_missing = M_env[i, :L].all(axis=1)
                time_valid[i, :L] = (~feat_all_missing).astype(np.float32)
        M_compact = time_valid
    else:
        M_compact = (1.0 - M_env).astype(np.float32)
        for i in range(len(M_compact)):
            L = L_seq[i]
            if L < X_env.shape[1]:
                M_compact[i, L:] = 0.0

    # ★ 剔除 L<=0 样本
    if drop_short_seq:
        for sp in ['train', 'val', 'test']:
            before = len(splits[sp])
            splits[sp] = [i for i in splits[sp] if L_seq[i] > 0]
            after = len(splits[sp])
            if before != after:
                print(f"  drop_short_seq: {sp} {before} → {after}")

    class SiltationDataset(Dataset):
        def __init__(self, indices):
            self.indices = np.array(indices)
        def __len__(self): return len(self.indices)
        def __getitem__(self, k):
            i = self.indices[k]
            import torch
            return {
                'env_seq': torch.from_numpy(X_env[i]),
                'mask': torch.from_numpy(M_compact[i]),
                'static': torch.from_numpy(X_static[i]),
                'unit_id': int(meta.loc[i, 'unit_id']),
                'y': float(y[i]),
                'y_raw': float(y_raw[i]),
                'L': int(L_seq[i]),
            }

    def collate(batch):
        import torch
        return {
            'env_seq': torch.stack([b['env_seq'] for b in batch]),
            'mask': torch.stack([b['mask'] for b in batch]),
            'static': torch.stack([b['static'] for b in batch]),
            'unit_id': torch.tensor([b['unit_id'] for b in batch], dtype=torch.long),
            'y': torch.tensor([b['y'] for b in batch], dtype=torch.float32),
            'y_raw': torch.tensor([b['y_raw'] for b in batch], dtype=torch.float32),
            'L': torch.tensor([b['L'] for b in batch], dtype=torch.long),
        }

    loaders = {}
    for sp in ['train', 'val', 'test']:
        ds = SiltationDataset(splits[sp])
        loaders[sp] = DataLoader(
            ds, batch_size=batch_size, shuffle=(sp == 'train'),
            num_workers=num_workers, collate_fn=collate, pin_memory=True)

    info = {
        'unit_to_id': unit_to_id, 'n_units': len(unit_list),
        'n_env': X_env.shape[2], 'n_static': X_static.shape[1],
        't_max': X_env.shape[1],
        'n_samples': {sp: len(splits[sp]) for sp in ['train', 'val', 'test']},
    }
    return loaders['train'], loaders['val'], loaders['test'], info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=str(DEFAULT_DATA_DIR))
    args = parser.parse_args()
    make_split(args.data_dir)