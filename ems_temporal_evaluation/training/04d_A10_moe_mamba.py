"""
========================================================================
04d_A10_moe_mamba.py
========================================================================
A10: MoE-Mamba 替代 PG 模块
  - K=3 个独立的小 Mamba 专家 (d_model=64, n_layers=2)
  - unit_id 通过 gating 软选择哪个专家,初始化用响应签名 K-means
  - 配合 ZI 双头,不再用 PG

预期:R² > 0.62 算成功,> 0.65 算大成功
显存:约 8-10GB
时间:约 2-2.5 小时

用法:
    nohup python 04d_A10_moe_mamba.py > 04d_A10.log 2>&1 &
"""

import os, sys, json, time, logging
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
MambaBackbone = models_module.MambaBackbone
StaticFiLM = models_module.StaticFiLM
from step_d3_split_dataset import build_dataloaders

# ============================================================
# 配置
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'mamba_data'
RESULTS_DIR = ROOT / 'results_v2'
CKPT_DIR = ROOT / 'checkpoints_v2'
LOG_DIR = ROOT / 'logs_v2'
for d in [RESULTS_DIR, CKPT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456]
BATCH_SIZE = 128
N_EXPERTS = 3
N_EPOCHS = 100
PATIENCE = 20
ZI_WARMUP_EPOCHS = 15
LAMBDA_BCE = 1.0
LAMBDA_GATE_DIV = 0.05  # gating 多样性正则
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

EXP_ID = 'A10_MoEMamba_ZI'

# ============================================================
# MoE-Mamba Backbone
# ============================================================
class MoEMambaBackbone(nn.Module):
    """K 个独立 Mamba 专家 + unit-id gating 软加权混合.
    每个专家用 d_model=64, n_layers=2,K=3 总参数和原 A4 相当。
    """
    def __init__(self, n_env, d_model, n_layers, n_experts, n_units,
                 d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        # K 个专家,每个独立 Mamba
        self.experts = nn.ModuleList([
            MambaBackbone(n_env=n_env, d_model=d_model, n_layers=n_layers,
                          d_state=d_state, d_conv=d_conv, expand=expand,
                          dropout=dropout)
            for _ in range(n_experts)
        ])
        # gating: unit_id → expert weights
        self.gate = nn.Embedding(n_units, n_experts)
        # 多样性损失需要的引用
        self.last_gate_weights = None

    def init_gate_from_assignments(self, assignments):
        """用 K-means 软分配初始化 gating logits"""
        with torch.no_grad():
            init = torch.zeros(self.gate.num_embeddings, self.n_experts)
            for u, k in assignments.items():
                init[u, k] = 2.0  # softmax 后约等于 0.8 hard
            self.gate.weight.copy_(init)

    def forward(self, x, mask=None, lengths=None, unit_id=None,
                input_gate=None, input_bias=None,
                layer_gates=None, layer_biases=None):
        """
        x: (B, L, n_env), unit_id: (B,)
        """
        # gating
        gate_logits = self.gate(unit_id)              # (B, K)
        gate_weights = F.softmax(gate_logits, dim=-1) # (B, K)
        self.last_gate_weights = gate_weights         # 暂存供正则用

        # 每个专家分别 forward,然后加权混合
        # 为省显存可以 top-1 路由,但 dense 加权对小 K=3 也能接受
        h_mix = 0
        for k in range(self.n_experts):
            h_k = self.experts[k](x, mask=mask, lengths=lengths)  # (B, L, d)
            w_k = gate_weights[:, k:k+1].unsqueeze(-1)             # (B, 1, 1)
            h_mix = h_mix + w_k * h_k
        return h_mix

    def gate_entropy_loss(self):
        """gating 多样性正则:让总体上 K 个专家被均匀使用"""
        if self.last_gate_weights is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        marginal = self.last_gate_weights.mean(dim=0)  # (K,)
        ent = -(marginal * (marginal + 1e-8).log()).sum()
        target = torch.log(torch.tensor(float(self.n_experts), device=marginal.device))
        return target - ent


# ============================================================
# SiltationModelMoE
# ============================================================
class SiltationModelMoE(nn.Module):
    """用 MoE-Mamba 替代原 SiltationModel 的 backbone + PG.
    其余部分(static FiLM + ZI 双头)保持不变。
    """
    def __init__(self, n_env=11, n_static=19, n_units=86,
                 d_model=64, n_layers=2, n_experts=3,
                 use_zi=True, use_static_film=True,
                 backbone_kw=None):
        super().__init__()
        self.use_zi = use_zi
        self.use_static_film = use_static_film
        backbone_kw = backbone_kw or {}
        self.backbone = MoEMambaBackbone(
            n_env=n_env, d_model=d_model, n_layers=n_layers,
            n_experts=n_experts, n_units=n_units, **backbone_kw)
        self.unit_emb = nn.Embedding(n_units, d_model)
        self.static_proj = nn.Sequential(
            nn.Linear(n_static, d_model), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(d_model, d_model))
        if use_static_film:
            self.static_film = StaticFiLM(n_static, d_model)
        fusion_dim = d_model * 3
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, d_model), nn.SiLU(), nn.Dropout(0.4),
            nn.LayerNorm(d_model))
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Dropout(0.3),
            nn.Linear(d_model, 1))
        if use_zi:
            self.cls_head = nn.Sequential(
                nn.Linear(d_model, d_model), nn.SiLU(), nn.Dropout(0.3),
                nn.Linear(d_model, 1))

    def forward(self, env_seq, mask, static, unit_id, lengths=None):
        h = self.backbone(env_seq, mask=mask, lengths=lengths, unit_id=unit_id)
        m3 = mask.unsqueeze(-1)
        pooled = (h * m3).sum(1) / (m3.sum(1) + 1e-6)
        spatial = self.unit_emb(unit_id)
        if self.use_static_film:
            pooled = self.static_film(pooled, static)
        static_h = self.static_proj(static)
        fused = torch.cat([pooled, spatial, static_h], dim=-1)
        z = self.fusion(fused)
        reg = self.reg_head(z).squeeze(-1)
        zlogit = self.cls_head(z).squeeze(-1) if self.use_zi else None
        return reg, zlogit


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
    model.eval()
    preds, tgts, raws = [], [], []
    with torch.no_grad():
        for batch in loader:
            env_seq = batch['env_seq'].to(DEVICE, non_blocking=True)
            mask = batch['mask'].to(DEVICE, non_blocking=True)
            static = batch['static'].to(DEVICE, non_blocking=True)
            uid = batch['unit_id'].to(DEVICE, non_blocking=True)
            lengths = batch['L'].to(DEVICE, non_blocking=True)
            reg, zlogit = model(env_seq, mask, static, uid, lengths=lengths)
            if model.use_zi and zlogit is not None:
                p_zero = torch.sigmoid(zlogit)
                pred = (1 - p_zero) * torch.clamp(reg, min=0.0)
            else:
                pred = reg
            preds.append(pred.cpu().numpy())
            tgts.append(batch['y'].numpy())
            raws.append(batch['y_raw'].numpy())
    return np.concatenate(preds), np.concatenate(tgts), np.concatenate(raws)


def compute_metrics(y_true_raw, y_pred_log, is_zero):
    y_true_log = np.log1p(y_true_raw)
    y_pred_log_clip = np.maximum(y_pred_log, 0)
    y_pred_raw = np.expm1(y_pred_log_clip)
    m = {'r2': float(r2_score(y_true_log, y_pred_log)),
         'mae_log': float(mean_absolute_error(y_true_log, y_pred_log)),
         'r2_raw': float(r2_score(y_true_raw, y_pred_raw)),
         'mae': float(mean_absolute_error(y_true_raw, y_pred_raw))}
    m['mae_zero'] = float(mean_absolute_error(
        y_true_raw[is_zero], y_pred_raw[is_zero])) if is_zero.sum() else None
    m['mae_nonzero'] = float(mean_absolute_error(
        y_true_raw[~is_zero], y_pred_raw[~is_zero])) if (~is_zero).sum() else None
    return m


def get_response_signature_assignments(train_loader, n_experts, n_env, n_units):
    """用响应签名 K-means 软分配,初始化 gating"""
    unit_data = {}
    for batch in train_loader:
        uids = batch['unit_id'].numpy()
        ys = batch['y_raw'].numpy()
        env_seq = batch['env_seq'].numpy()
        mask = batch['mask'].numpy()
        for k in range(len(uids)):
            u = int(uids[k]); L = int(batch['L'][k])
            if L == 0: continue
            valid = mask[k, :L] > 0.5
            if valid.sum() == 0: continue
            env_mean = env_seq[k, :L][valid].mean(axis=0)
            unit_data.setdefault(u, {'y':[], 'env':[]})
            unit_data[u]['y'].append(ys[k])
            unit_data[u]['env'].append(env_mean)
    sigs, ids = [], []
    for u, d in unit_data.items():
        if len(d['y']) < 5:
            sig = np.zeros(n_env + 2, dtype=np.float32)
        else:
            ys = np.array(d['y']); envs = np.array(d['env'])
            sig_r = np.zeros(n_env, dtype=np.float32)
            for di in range(n_env):
                if envs[:, di].std() > 1e-6:
                    r, _ = spearmanr(envs[:, di], ys)
                    sig_r[di] = 0.0 if np.isnan(r) else r
            extra = np.array([np.log1p(ys.mean()),
                              np.log1p(ys.std() if len(ys) > 1 else 0)], dtype=np.float32)
            sig = np.concatenate([sig_r, extra])
        sigs.append(sig); ids.append(u)
    sigs = np.nan_to_num(np.array(sigs))
    sigs_z = (sigs - sigs.mean(0)) / (sigs.std(0) + 1e-6)
    km = KMeans(n_clusters=n_experts, random_state=42, n_init=20).fit(sigs_z)
    return {int(i): int(p) for i, p in zip(ids, km.labels_)}


def train_one(seed, train_loader, val_loader, test_loader, n_units, n_env,
              assignments, logger):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SiltationModelMoE(
        n_env=n_env, n_static=19, n_units=n_units,
        d_model=64, n_layers=2, n_experts=N_EXPERTS,
        use_zi=True, use_static_film=True,
        backbone_kw=dict(d_state=16, d_conv=4, expand=2, dropout=0.2),
    ).to(DEVICE)
    # 用 K-means 软分配初始化 gating
    model.backbone.init_gate_from_assignments(assignments)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Params: {n_params:,}, seed={seed}, K_experts={N_EXPERTS}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

    best_val_r2 = -1e9; best_state = None; best_epoch = -1; patience_ctr = 0

    for epoch in range(N_EPOCHS):
        model.train()
        for batch in train_loader:
            env_seq = batch['env_seq'].to(DEVICE, non_blocking=True)
            mask = batch['mask'].to(DEVICE, non_blocking=True)
            static = batch['static'].to(DEVICE, non_blocking=True)
            uid = batch['unit_id'].to(DEVICE, non_blocking=True)
            tgt = batch['y'].to(DEVICE, non_blocking=True)
            lengths = batch['L'].to(DEVICE, non_blocking=True)
            is_zero = (batch['y_raw'] == 0).float().to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            reg, zlogit = model(env_seq, mask, static, uid, lengths=lengths)

            nonzero_mask = 1.0 - is_zero
            n_nz = nonzero_mask.sum().clamp(min=1)
            mse_per = F.mse_loss(reg, tgt, reduction='none')
            mse = (mse_per * nonzero_mask).sum() / n_nz
            if epoch >= ZI_WARMUP_EPOCHS:
                bce = F.binary_cross_entropy_with_logits(zlogit, is_zero)
                loss = mse + LAMBDA_BCE * bce
            else:
                loss = mse
            # gating 多样性正则
            loss = loss + LAMBDA_GATE_DIV * model.backbone.gate_entropy_loss()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        val_pred, val_tgt, _ = evaluate(model, val_loader)
        val_r2 = r2_score(val_tgt, val_pred)
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2; best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            if epoch >= 15: patience_ctr += 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"  epoch {epoch+1}/{N_EPOCHS}: val_R2={val_r2:.4f}, "
                        f"best={best_val_r2:.4f}@{best_epoch+1}, loss={loss.item():.4f}")
        if patience_ctr >= PATIENCE:
            logger.info(f"  early stop at epoch {epoch+1}"); break

    model.load_state_dict(best_state)
    test_pred, test_tgt, test_raw = evaluate(model, test_loader)
    train_pred, train_tgt, _ = evaluate(model, train_loader)
    m = compute_metrics(test_raw, test_pred, test_raw == 0)
    m['train_r2'] = float(r2_score(train_tgt, train_pred))
    m['overfit_gap'] = m['train_r2'] - m['r2']
    m['best_val_r2'] = float(best_val_r2)
    m['best_epoch'] = best_epoch + 1
    m['n_params'] = n_params
    m['seed'] = seed
    return m, best_state, test_pred


def main():
    print("=" * 70)
    print(f"04d {EXP_ID}: MoE-Mamba ({N_EXPERTS} experts) + ZI 替代 PG")
    print("=" * 70)
    result_path = RESULTS_DIR / f'{EXP_ID}.json'
    if result_path.exists():
        print(f"{EXP_ID} 已存在,跳过"); return

    train_loader, val_loader, test_loader, info = build_dataloaders(
        batch_size=BATCH_SIZE, num_workers=2, data_dir=DATA_DIR)
    print(f"Train={info['n_samples']['train']}, Val={info['n_samples']['val']}, "
          f"Test={info['n_samples']['test']}, n_units={info['n_units']}, "
          f"n_env={info['n_env']}")

    print("\n响应签名 K-means 软分配 (作为 gating 初始化)...")
    assignments = get_response_signature_assignments(
        train_loader, N_EXPERTS, info['n_env'], info['n_units'])
    counts = pd.Series(list(assignments.values())).value_counts().sort_index()
    print(f"  分布: {counts.to_dict()}")

    logger = setup_logger(EXP_ID)
    logger.info("=" * 70)
    logger.info(f"开始训练: {EXP_ID}")
    logger.info("=" * 70)
    all_seed_metrics, all_preds = [], []
    t0 = time.time()
    for seed in SEEDS:
        try:
            m, best_state, test_pred = train_one(
                seed, train_loader, val_loader, test_loader,
                info['n_units'], info['n_env'], assignments, logger)
            all_seed_metrics.append(m)
            all_preds.append(test_pred)
            logger.info(f"  seed={seed}: R²={m['r2']:.4f}, MAE={m['mae']:.1f}, "
                        f"Zero-MAE={m['mae_zero']}, Overfit={m['overfit_gap']:.3f}")
            torch.save(best_state, CKPT_DIR / f'{EXP_ID}_seed{seed}.pt')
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
        summary = {'exp_id': EXP_ID,
                   'config': {'n_experts': N_EXPERTS, 'd_model': 64, 'n_layers': 2},
                   'all_seeds': all_seed_metrics, 'mean': mean, 'std': std,
                   'elapsed_sec': elapsed}
        if len(all_preds) >= 2:
            ens = np.mean(np.stack(all_preds), axis=0)
            test_raw = np.concatenate([b['y_raw'].numpy() for b in test_loader])
            ens_m = compute_metrics(test_raw, ens, test_raw == 0)
            logger.info(f"  >>> Ensemble: R²={ens_m['r2']:.4f}")
            summary['ensemble'] = ens_m
        with open(result_path, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"\n  >>> {EXP_ID}: R²={mean['r2']:.4f}±{std['r2']:.4f}, "
                    f"耗时 {elapsed/60:.1f} 分钟")
    print(f"全部完成,总耗时 {elapsed/3600:.2f} 小时")


if __name__ == '__main__':
    main()
