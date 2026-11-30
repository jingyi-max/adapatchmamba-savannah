"""
========================================================================
04_train_dl.py  v2  (修复版)
========================================================================
相对 v1 关键变化:
  ★ 1. 修复 ZI 损失实现:MSE 只对非零样本算 (对应开题公式 3-6)
       这是 ZI 不带正增益的直接原因
  ★ 2. 修复推理:用软融合 ŷ = (1-p_zero) * μ_pos (对应开题公式 3-7)
       不再用硬截断 ZI_THRESHOLD
  ★ 3. 丢弃 L=0 的空样本 (37 条),否则 padding mask 全 0 让 Mamba 状态全 0
  ★ 4. PG 初始化用响应签名 (env-y spearman) 而不是静态特征前 2 维
       开题报告的物理依据要求是按"响应模式"聚类,代码里以前是按"VA量级"
  ★ 5. PG 加 entropy diversity loss 避免 prototype 塌缩
  ★ 6. Mamba 专属配置升级 (d_state=16, d_conv=4, n_layers=3, longer warmup)
  ★ 7. n_env 参数化(支持 9 / 11 / 13 维)
  ★ 8. 给训练数据传 lengths 参数到 backbone (反向 Mamba 修复需要)
"""

import os
import sys
import json
import time
import logging
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.cluster import KMeans
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
models_module = import_module('02_models')
SiltationModel = models_module.SiltationModel
from step_d3_split_dataset import build_dataloaders

# ============================================================
# 配置
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'mamba_data'
RESULTS_DIR = ROOT / 'results_v2_t180'
CKPT_DIR = ROOT / 'checkpoints_v2'
LOG_DIR = ROOT / 'logs_v2'
for d in [RESULTS_DIR, CKPT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 训练规模
N_EPOCHS = 80
N_EPOCHS_MAMBA = 100      # ★ Mamba 收敛慢一点,给多
D_MODEL = 64
N_LAYERS = 2
SEEDS = [42, 123, 456]
BATCH_SIZE = 128
PATIENCE = 20
N_PROTOTYPES = 3
LAMBDA_BCE = 1.0
LAMBDA_PG_DIV = 0.05      # ★ PG 多样性正则权重
ZI_WARMUP_EPOCHS = 15
MIN_EPOCHS = 25
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ★ 每个 backbone 的专属超参 (Mamba 加深加大)
PER_BACKBONE_CFG = {
    'mamba':        dict(lr=1e-3, d_model=96, n_layers=3, weight_decay=2e-2,
                          backbone_kw=dict(d_state=16, d_conv=4, expand=2, dropout=0.2)),
    'mamba_ms':     dict(lr=1e-3, d_model=96, n_layers=2, weight_decay=2e-2,
                          backbone_kw=dict(d_state=16, d_conv=4, expand=2, dropout=0.2)),
    'lstm':         dict(lr=5e-4, d_model=64, n_layers=2, weight_decay=1e-2,
                          backbone_kw={}),
    'transformer':  dict(lr=5e-4, d_model=64, n_layers=2, weight_decay=1e-2,
                          backbone_kw={}),
    'patchtst':     dict(lr=5e-4, d_model=64, n_layers=2, weight_decay=1e-2,
                          backbone_kw={}),
    'itransformer': dict(lr=5e-4, d_model=64, n_layers=2, weight_decay=1e-2,
                          backbone_kw={}),
}

# ============================================================
# 实验清单
# ============================================================
EXPERIMENTS = [
    # 基线 (无 ZI/PG)
    dict(id='M3_LSTM',         backbone='lstm',         use_zi=False, use_pg=False, group='baseline'),
    dict(id='M4_Transformer',  backbone='transformer',  use_zi=False, use_pg=False, group='baseline'),
    dict(id='M5_PatchTST',     backbone='patchtst',     use_zi=False, use_pg=False, group='baseline'),
    dict(id='M6_iTransformer', backbone='itransformer', use_zi=False, use_pg=False, group='baseline'),
    dict(id='M7_Mamba',        backbone='mamba',        use_zi=False, use_pg=False, group='baseline'),
    # 消融
    dict(id='A2_Mamba_ZI',     backbone='mamba',        use_zi=True,  use_pg=False, group='ablation'),
    dict(id='A3_Mamba_PG',     backbone='mamba',        use_zi=False, use_pg=True,  group='ablation'),
    dict(id='A4_Mamba_ZI_PG',  backbone='mamba',        use_zi=True,  use_pg=True,  group='ablation'),
    # 跨架构 (注:C1/C2/C3 现在也能享受到 PG 的真正注入,公平对照)
    dict(id='C1_LSTM_ZI_PG',   backbone='lstm',         use_zi=True,  use_pg=True,  group='cross'),
    dict(id='C2_TF_ZI_PG',     backbone='transformer',  use_zi=True,  use_pg=True,  group='cross'),
    dict(id='C3_PT_ZI_PG',     backbone='patchtst',     use_zi=True,  use_pg=True,  group='cross'),
    # 多尺度 Mamba (新增,可选)
    dict(id='A5_MambaMS_ZI_PG', backbone='mamba_ms',    use_zi=True,  use_pg=True,  group='ablation'),
]


# ============================================================
# 工具
# ============================================================
def setup_logger(exp_id):
    logger = logging.getLogger(exp_id)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(LOG_DIR / f'{exp_id}.log', mode='w')
    sh = logging.StreamHandler()
    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
    fh.setFormatter(fmt); sh.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(sh)
    return logger


def evaluate(model, loader):
    """★ 修复:推理使用软融合,不再用硬阈值截断"""
    model.eval()
    preds, targets, raws = [], [], []
    with torch.no_grad():
        for batch in loader:
            env_seq = batch['env_seq'].to(DEVICE)
            mask = batch['mask'].to(DEVICE)
            static = batch['static'].to(DEVICE)
            uid = batch['unit_id'].to(DEVICE)
            lengths = batch['L'].to(DEVICE)
            reg, zlogit = model(env_seq, mask, static, uid, lengths=lengths)
            if model.use_zi and zlogit is not None:
                p_zero = torch.sigmoid(zlogit)
                p_nonzero = 1.0 - p_zero
                reg_pos = torch.clamp(reg, min=0.0)
                pred = p_nonzero * reg_pos       # ★ 软融合
            else:
                pred = reg
            preds.append(pred.cpu().numpy())
            targets.append(batch['y'].numpy())
            raws.append(batch['y_raw'].numpy())
    return np.concatenate(preds), np.concatenate(targets), np.concatenate(raws)


def compute_metrics(y_true_raw, y_pred_log, is_zero):
    y_true_log = np.log1p(y_true_raw)
    y_pred_log_clip = np.maximum(y_pred_log, 0)
    y_pred_raw = np.expm1(y_pred_log_clip)
    m = {
        'r2': float(r2_score(y_true_log, y_pred_log)),
        'mae_log': float(mean_absolute_error(y_true_log, y_pred_log)),
        'r2_raw': float(r2_score(y_true_raw, y_pred_raw)),
        'mae': float(mean_absolute_error(y_true_raw, y_pred_raw)),
    }
    m['mae_zero'] = float(mean_absolute_error(
        y_true_raw[is_zero], y_pred_raw[is_zero])) if is_zero.sum() else None
    m['mae_nonzero'] = float(mean_absolute_error(
        y_true_raw[~is_zero], y_pred_raw[~is_zero])) if (~is_zero).sum() else None
    return m


def get_proto_init_v2(train_loader, n_proto, n_env):
    """★ v2 升级:用响应签名 (env-y spearman) 做 K-means,不再用静态特征。
    每个 unit 的签名 = 该 unit 在 train 集上每维 env 的"暴露聚合 vs y" 的 spearman r。
    这才是开题报告里"响应原型"的本意。
    """
    unit_data = {}   # unit -> {'y':[...], 'env_mean':[(n_env)]}
    for batch in train_loader:
        uids = batch['unit_id'].numpy()
        ys = batch['y_raw'].numpy()
        env_seq = batch['env_seq'].numpy()
        mask = batch['mask'].numpy()
        for k in range(len(uids)):
            u = int(uids[k])
            L = int(batch['L'][k])
            if L == 0: continue
            valid_mask = mask[k, :L] > 0.5
            if valid_mask.sum() == 0: continue
            env_mean = env_seq[k, :L][valid_mask].mean(axis=0)
            unit_data.setdefault(u, {'y':[], 'env':[]})
            unit_data[u]['y'].append(ys[k])
            unit_data[u]['env'].append(env_mean)

    sigs, ids = [], []
    for u, d in unit_data.items():
        if len(d['y']) < 5:
            sig = np.zeros(n_env + 2, dtype=np.float32)
        else:
            ys = np.array(d['y'])
            envs = np.array(d['env'])
            sig_r = np.zeros(n_env, dtype=np.float32)
            for di in range(n_env):
                if envs[:, di].std() > 1e-6:
                    r, _ = spearmanr(envs[:, di], ys)
                    sig_r[di] = 0.0 if np.isnan(r) else r
            # 额外补 2 个统计:log mean y, log std y (提供量级信息)
            extra = np.array([np.log1p(ys.mean()),
                              np.log1p(ys.std() if len(ys) > 1 else 0)],
                             dtype=np.float32)
            sig = np.concatenate([sig_r, extra])
        sigs.append(sig); ids.append(u)

    sigs = np.nan_to_num(np.array(sigs))
    # 标准化
    sigs_z = (sigs - sigs.mean(0)) / (sigs.std(0) + 1e-6)
    km = KMeans(n_clusters=n_proto, random_state=42, n_init=20).fit(sigs_z)
    assignments = {int(i): int(p) for i, p in zip(ids, km.labels_)}
    print(f"  [PG 响应原型聚类] {n_proto} 个原型,样本分布:")
    counts = pd.Series(list(assignments.values())).value_counts().sort_index()
    print(f"    {counts.to_dict()}")
    return assignments


# ============================================================
# 训练单模型
# ============================================================
def train_one(exp_cfg, seed, train_loader, val_loader, test_loader,
              n_units, proto_init, n_env, logger):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    bb = exp_cfg['backbone']
    cfg = PER_BACKBONE_CFG.get(bb, PER_BACKBONE_CFG['lstm'])
    logger.info(f"  Per-backbone hyperparams for {bb}: lr={cfg['lr']}, "
                f"d_model={cfg['d_model']}, n_layers={cfg['n_layers']}, "
                f"wd={cfg['weight_decay']}, kw={cfg['backbone_kw']}")

    model = SiltationModel(
        backbone=bb, n_env=n_env, n_static=19, n_units=n_units,
        d_model=cfg['d_model'], n_layers=cfg['n_layers'],
        use_zi=exp_cfg['use_zi'], use_pg=exp_cfg['use_pg'],
        n_prototypes=N_PROTOTYPES,
        proto_init=proto_init if exp_cfg['use_pg'] else None,
        backbone_kw=cfg['backbone_kw'],
        use_static_film=True,                # ★ 静态 FiLM 默认开
        pg_inject_mode='input',              # ★ PG 真正注入 input projection
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Params: {n_params:,}, seed={seed}")

    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    n_epochs = N_EPOCHS_MAMBA if 'mamba' in bb else N_EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_val_r2 = -1e9
    best_state = None
    best_epoch = -1
    patience_ctr = 0

    for epoch in range(n_epochs):
        model.train()
        for batch in train_loader:
            env_seq = batch['env_seq'].to(DEVICE)
            mask = batch['mask'].to(DEVICE)
            static = batch['static'].to(DEVICE)
            uid = batch['unit_id'].to(DEVICE)
            tgt = batch['y'].to(DEVICE)
            lengths = batch['L'].to(DEVICE)
            is_zero = (batch['y_raw'] == 0).float().to(DEVICE)

            optimizer.zero_grad()
            reg, zlogit = model(env_seq, mask, static, uid, lengths=lengths)

            if model.use_zi and zlogit is not None:
                # ★ 关键修复:MSE 只对非零样本算
                nonzero_mask = 1.0 - is_zero
                n_nz = nonzero_mask.sum().clamp(min=1)
                mse_per = F.mse_loss(reg, tgt, reduction='none')
                mse = (mse_per * nonzero_mask).sum() / n_nz
                if epoch >= ZI_WARMUP_EPOCHS:
                    bce = F.binary_cross_entropy_with_logits(zlogit, is_zero)
                    loss = mse + LAMBDA_BCE * bce
                else:
                    loss = mse
            else:
                loss = F.mse_loss(reg, tgt)

            # ★ PG 多样性正则
            if exp_cfg['use_pg'] and hasattr(model, 'pg'):
                loss = loss + LAMBDA_PG_DIV * model.pg.entropy_loss()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        # eval
        val_pred_log, val_tgt_log, _ = evaluate(model, val_loader)
        val_r2 = r2_score(val_tgt_log, val_pred_log)
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            if epoch >= MIN_EPOCHS:
                patience_ctr += 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"  epoch {epoch+1}/{n_epochs}: val_R2={val_r2:.4f}, "
                        f"best={best_val_r2:.4f}@{best_epoch+1}, loss={loss.item():.4f}")
        if patience_ctr >= PATIENCE:
            logger.info(f"  early stop at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    test_pred_log, test_tgt_log, test_raw = evaluate(model, test_loader)
    train_pred_log, train_tgt_log, train_raw = evaluate(model, train_loader)
    test_is_zero = (test_raw == 0)
    metrics = compute_metrics(test_raw, test_pred_log, test_is_zero)
    metrics['train_r2'] = float(r2_score(train_tgt_log, train_pred_log))
    metrics['overfit_gap'] = metrics['train_r2'] - metrics['r2']
    metrics['best_val_r2'] = float(best_val_r2)
    metrics['best_epoch'] = best_epoch + 1
    metrics['n_params'] = n_params
    metrics['seed'] = seed
    return metrics, best_state, test_pred_log, test_tgt_log


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='all',
                        help='only run this exp_id, or all')
    parser.add_argument('--data_dir', type=str, default=str(DATA_DIR),
                        help='覆盖 DATA_DIR,用于 180 天窗口数据')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"训练规模: N_EPOCHS={N_EPOCHS} (mamba {N_EPOCHS_MAMBA}), "
          f"seeds={SEEDS}, batch={BATCH_SIZE}")
    print(f"数据目录: {data_dir}")
    print("=" * 70)

    train_loader, val_loader, test_loader, info = build_dataloaders(
        batch_size=BATCH_SIZE, num_workers=2, data_dir=data_dir)
    n_units = info['n_units']
    n_env = info['n_env']
    print(f"Train={info['n_samples']['train']}, "
          f"Val={info['n_samples']['val']}, "
          f"Test={info['n_samples']['test']}, "
          f"n_units={n_units}, n_env={n_env}, n_static={info['n_static']}, "
          f"t_max={info['t_max']}")

    # ★ PG 用响应签名初始化
    print("\n计算响应签名做 PG 原型聚类...")
    proto_init = get_proto_init_v2(train_loader, N_PROTOTYPES, n_env)

    exps_to_run = EXPERIMENTS if args.exp == 'all' else \
                  [e for e in EXPERIMENTS if e['id'] == args.exp]
    if not exps_to_run:
        print(f"未找到实验 {args.exp}"); return

    overall_t0 = time.time()
    for ei, exp_cfg in enumerate(exps_to_run, 1):
        exp_id = exp_cfg['id']
        result_path = RESULTS_DIR / f'{exp_id}.json'
        if result_path.exists():
            print(f"\n[{ei}/{len(exps_to_run)}] {exp_id}: 已存在,跳过")
            continue

        logger = setup_logger(exp_id)
        logger.info("=" * 70)
        logger.info(f"[{ei}/{len(exps_to_run)}] 开始训练: {exp_id}")
        logger.info(f"  config: {exp_cfg}")
        logger.info("=" * 70)

        all_seed_metrics = []
        all_preds_per_seed = []
        t0 = time.time()
        for seed in SEEDS:
            try:
                metrics, best_state, test_pred, _ = train_one(
                    exp_cfg, seed, train_loader, val_loader, test_loader,
                    n_units, proto_init, n_env, logger)
                all_preds_per_seed.append(test_pred)
                all_seed_metrics.append(metrics)
                logger.info(f"  seed={seed} 完成: test_R2={metrics['r2']:.4f}, "
                            f"MAE={metrics['mae']:.1f}, "
                            f"Zero-MAE={metrics['mae_zero']}, "
                            f"Nonzero-MAE={metrics['mae_nonzero']}, "
                            f"Overfit={metrics['overfit_gap']:.3f}")
                torch.save(best_state, CKPT_DIR / f'{exp_id}_seed{seed}.pt')
            except Exception as e:
                logger.error(f"  seed={seed} 失败: {e}")
                import traceback; logger.error(traceback.format_exc())

        elapsed = time.time() - t0

        if all_seed_metrics:
            keys = ['r2', 'mae_log', 'r2_raw', 'mae', 'mae_zero', 'mae_nonzero',
                    'train_r2', 'overfit_gap', 'best_val_r2']
            mean = {k: float(np.mean([m[k] for m in all_seed_metrics if m[k] is not None]))
                    for k in keys}
            std = {k: float(np.std([m[k] for m in all_seed_metrics if m[k] is not None]))
                   for k in keys}
            summary = {
                'exp_id': exp_id, 'config': exp_cfg, 'all_seeds': all_seed_metrics,
                'mean': mean, 'std': std, 'elapsed_sec': elapsed,
            }
            # 多种子集成
            if len(all_preds_per_seed) >= 2:
                ensemble_pred = np.mean(np.stack(all_preds_per_seed), axis=0)
                test_raw = []
                for batch in test_loader:
                    test_raw.append(batch['y_raw'].numpy())
                test_raw = np.concatenate(test_raw)
                ens_metrics = compute_metrics(test_raw, ensemble_pred, test_raw == 0)
                logger.info(f"  >>> Ensemble: R²={ens_metrics['r2']:.4f}, "
                            f"MAE={ens_metrics['mae']:.1f}, "
                            f"Zero-MAE={ens_metrics['mae_zero']:.1f}")
                summary['ensemble'] = ens_metrics

            with open(result_path, 'w') as f:
                json.dump(summary, f, indent=2)
            logger.info(f"\n  >>> {exp_id} 汇总: R2={mean['r2']:.4f} ± {std['r2']:.4f}, "
                        f"耗时={elapsed/60:.1f} 分钟\n")

    overall_elapsed = time.time() - overall_t0
    print(f"\n所有实验完成,总耗时 {overall_elapsed/3600:.2f} 小时")


if __name__ == '__main__':
    main()
