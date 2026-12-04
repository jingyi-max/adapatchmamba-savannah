"""
========================================================================
04i_A22_AdaPatchMamba_ZI_MoE.py
========================================================================
A22: 自适应归一化 PatchMamba + ZI + MoE
  - 在 A20 PatchMamba 基础上加 AdaMamba 风格的"自适应归一化模块"
  - 输入序列先经过 RevIN (Reversible Instance Normalization) 归一化
  - RevIN 学习每个 batch 内的均值/方差,适应非平稳

设计依据:
  - AdaMamba (arXiv 2512.06929, 2025.12): Adaptive Normalization Block
  - Non-stationary Transformer (NeurIPS 2022) RevIN 原始论文

预期:R² 可能在 A20 (预计 0.66) 基础上 +0.005,Zero-MAE 改善
时间:约 2.5h
显存:~8 GB

用法:
    cd /data2/wjy/siltation_exp/code
    nohup python 04i_A22_AdaPatchMamba_ZI_MoE.py > 04i_A22.log 2>&1 &
"""

import os, sys, json, time, logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error

sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
models_module = import_module('02_models')
StaticFiLM = models_module.StaticFiLM
A10_module = import_module('04d_A10_moe_mamba')
get_response_signature_assignments = A10_module.get_response_signature_assignments
A20_module = import_module('04i_A20_PatchMamba_ZI_MoE')
PatchTokenizer = A20_module.PatchTokenizer
PatchMambaExpert = A20_module.PatchMambaExpert
from step_d3_split_dataset import build_dataloaders

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'mamba_data'
RESULTS_DIR = ROOT / 'results_v2'
CKPT_DIR = ROOT / 'checkpoints_v2'
LOG_DIR = ROOT / 'logs_v2'
for d in [RESULTS_DIR, CKPT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 1024]
BATCH_SIZE = 128
N_EXPERTS = 3
N_EPOCHS = 100
PATIENCE = 20
ZI_WARMUP_EPOCHS = 15
LAMBDA_BCE = 1.0
LAMBDA_GATE_DIV = 0.05
PATCH_LEN = 8
PATCH_STRIDE = 4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EXP_ID = 'A22_AdaPatchMamba_ZI_MoE'


# ============================================================
# RevIN — Reversible Instance Normalization
# (Kim et al. ICLR 2022, 用于非平稳时序)
# ============================================================
class RevIN(nn.Module):
    """对每个样本独立做 instance normalization,可学习仿射参数。
    输入: (B, L, C)
    """
    def __init__(self, n_features, eps=1e-5, affine=True):
        super().__init__()
        self.n_features = n_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.weight = nn.Parameter(torch.ones(n_features))
            self.bias = nn.Parameter(torch.zeros(n_features))

    def forward(self, x, mask=None):
        # x: (B, L, C)
        if mask is not None:
            m3 = mask.unsqueeze(-1)  # (B, L, 1)
            valid_count = m3.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1, 1)
            mean = (x * m3).sum(dim=1, keepdim=True) / valid_count
            var = ((x - mean) ** 2 * m3).sum(dim=1, keepdim=True) / valid_count
        else:
            mean = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            x_norm = x_norm * self.weight + self.bias
        return x_norm


# ============================================================
# AdaPatchMamba backbone (RevIN + PatchMamba)
# ============================================================
class AdaPatchMoEMambaBackbone(nn.Module):
    def __init__(self, n_env, d_model, n_layers, n_experts, n_units,
                 patch_len=8, stride=4, d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        # ★ 关键新增:RevIN 自适应归一化
        self.revin = RevIN(n_features=n_env, eps=1e-5, affine=True)
        self.tokenizer = PatchTokenizer(n_env, d_model, patch_len, stride)
        self.experts = nn.ModuleList([
            PatchMambaExpert(d_model, n_layers, d_state, d_conv, expand, dropout)
            for _ in range(n_experts)
        ])
        self.gate = nn.Embedding(n_units, n_experts)
        self.last_gate_weights = None
        self._patch_mask = None

    def init_gate_from_assignments(self, assignments):
        with torch.no_grad():
            init = torch.zeros(self.gate.num_embeddings, self.n_experts)
            for u, k in assignments.items():
                init[u, k] = 2.0
            self.gate.weight.copy_(init)

    def forward(self, x, mask=None, lengths=None, unit_id=None, **kwargs):
        # ★ 先做 RevIN
        x_norm = self.revin(x, mask=mask)
        # 然后 patch tokenize
        h_patch, mask_patch, lengths_patch = self.tokenizer(x_norm, mask, lengths)
        self._patch_mask = mask_patch
        # gating + multi-expert
        gate_logits = self.gate(unit_id)
        gate_weights = F.softmax(gate_logits, dim=-1)
        self.last_gate_weights = gate_weights
        h_mix = 0
        for k in range(self.n_experts):
            h_k = self.experts[k](h_patch, mask=mask_patch, lengths=lengths_patch)
            w_k = gate_weights[:, k:k+1].unsqueeze(-1)
            h_mix = h_mix + w_k * h_k
        return h_mix

    def gate_entropy_loss(self):
        if self.last_gate_weights is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        marginal = self.last_gate_weights.mean(dim=0)
        ent = -(marginal * (marginal + 1e-8).log()).sum()
        target = torch.log(torch.tensor(float(self.n_experts), device=marginal.device))
        return target - ent


class SiltationModelAdaPatchMoE(nn.Module):
    def __init__(self, n_env=11, n_static=19, n_units=86,
                 d_model=64, n_layers=2, n_experts=3,
                 patch_len=8, stride=4,
                 use_zi=True, use_static_film=True,
                 backbone_kw=None):
        super().__init__()
        self.use_zi = use_zi
        self.use_static_film = use_static_film
        backbone_kw = backbone_kw or {}
        self.backbone = AdaPatchMoEMambaBackbone(
            n_env=n_env, d_model=d_model, n_layers=n_layers,
            n_experts=n_experts, n_units=n_units,
            patch_len=patch_len, stride=stride, **backbone_kw)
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
        m3 = self.backbone._patch_mask.unsqueeze(-1)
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
                pred = torch.clamp(reg, min=0.0)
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


def train_one(seed, train_loader, val_loader, test_loader, n_units, n_env,
              assignments, logger):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = SiltationModelAdaPatchMoE(
        n_env=n_env, n_static=19, n_units=n_units,
        d_model=64, n_layers=2, n_experts=N_EXPERTS,
        patch_len=PATCH_LEN, stride=PATCH_STRIDE,
        use_zi=True, use_static_film=True,
        backbone_kw=dict(d_state=16, d_conv=4, expand=2, dropout=0.2),
    ).to(DEVICE)
    model.backbone.init_gate_from_assignments(assignments)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Params: {n_params:,}, seed={seed}, RevIN=ON")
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
            nonzero_mask = 1.0 - is_zero if model.use_zi else torch.ones_like(is_zero)
            n_nz = nonzero_mask.sum().clamp(min=1)
            mse_per = F.mse_loss(reg, tgt, reduction='none')
            mse = (mse_per * nonzero_mask).sum() / n_nz
            if model.use_zi and epoch >= ZI_WARMUP_EPOCHS:
                bce = F.binary_cross_entropy_with_logits(zlogit, is_zero)
                loss = mse + LAMBDA_BCE * bce
            else:
                loss = mse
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
    m['n_params_trainable'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    m['seed'] = seed
    return m, best_state, test_pred


def main():
    print("=" * 70)
    print(f"04i {EXP_ID}: RevIN 自适应归一化 + PatchMamba + ZI + MoE")
    print("=" * 70)
    result_path = RESULTS_DIR / f'{EXP_ID}.json'
    if result_path.exists():
        print(f"{EXP_ID} 已存在,跳过"); return

    train_loader, val_loader, test_loader, info = build_dataloaders(
        batch_size=BATCH_SIZE, num_workers=2, data_dir=DATA_DIR)
    print(f"Train={info['n_samples']['train']}, n_units={info['n_units']}")

    print("\n响应签名 K-means 软分配 (K=3)...")
    assignments = get_response_signature_assignments(
        train_loader, N_EXPERTS, info['n_env'], info['n_units'])
    counts = pd.Series(list(assignments.values())).value_counts().sort_index()
    print(f"  分布: {counts.to_dict()}")

    logger = setup_logger(EXP_ID)
    all_seed_metrics, all_preds = [], []
    t0 = time.time()
    for seed in SEEDS:
        try:
            m, best_state, test_pred = train_one(
                seed, train_loader, val_loader, test_loader,
                info['n_units'], info['n_env'], assignments, logger)
            all_seed_metrics.append(m); all_preds.append(test_pred)
            logger.info(f"  seed={seed}: R²={m['r2']:.4f}, MAE={m['mae']:.1f}, "
                        f"Zero-MAE={m['mae_zero']}")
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
                   'config': {'n_experts': N_EXPERTS, 'patch_len': PATCH_LEN,
                              'stride': PATCH_STRIDE, 'use_revin': True,
                              'n_seeds': len(SEEDS), 'all_seeds': SEEDS,
                              'note': 'AdaPatchMamba with RevIN normalization'},
                   'all_seeds': all_seed_metrics, 'mean': mean, 'std': std,
                   'elapsed_sec': elapsed}
        if len(all_preds) >= 2:
            ens = np.mean(np.stack(all_preds), axis=0)
            test_raw = np.concatenate([b['y_raw'].numpy() for b in test_loader])
            ens_m = compute_metrics(test_raw, ens, test_raw == 0)
            logger.info(f"  >>> Ensemble: R²={ens_m['r2']:.4f}, Zero-MAE={ens_m['mae_zero']:.1f}")
            summary['ensemble'] = ens_m
            if len(all_preds) >= 3:
                ens_3 = np.mean(np.stack(all_preds[:3]), axis=0)
                summary['ensemble_3seed'] = compute_metrics(test_raw, ens_3, test_raw == 0)
        with open(result_path, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"\n  >>> {EXP_ID}: R²={mean['r2']:.4f}±{std['r2']:.4f}, "
                    f"耗时 {elapsed/60:.1f} 分钟")
    print(f"全部完成,总耗时 {elapsed/3600:.2f} 小时")


if __name__ == '__main__':
    main()
