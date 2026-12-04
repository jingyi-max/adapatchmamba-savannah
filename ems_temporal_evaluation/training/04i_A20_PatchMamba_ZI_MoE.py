"""
========================================================================
04i_A20_PatchMamba_ZI_MoE.py
========================================================================
A20: PatchMamba + ZI + MoE
  - 在 MoE-Mamba (A10) 基础上,前面加 1D Conv patching
  - Patching 把 90×11 序列变成 ~22×64 patch tokens
  - 然后 K=3 个 Mamba 专家在 patch token 上做选择性建模
  - ZI 双头 + Static FiLM 保持不变

设计依据(2025 文献):
  - C-Mamba (arXiv 2406.05316): PatchMamba 5/7 数据集 > PatchTST
  - TSMamba (arXiv 2411.02941): 标准设计就是 1D Conv patching + 双向 Mamba

预期:R² 集成 0.66-0.69,有概率反超 C3_new (0.6799)
时间:约 2.5h
显存:~8 GB

用法:
    cd /data2/wjy/siltation_exp/code
    nohup python 04i_A20_PatchMamba_ZI_MoE.py > 04i_A20.log 2>&1 &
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
MambaBackbone = models_module.MambaBackbone
StaticFiLM = models_module.StaticFiLM
A10_module = import_module('04d_A10_moe_mamba')
get_response_signature_assignments = A10_module.get_response_signature_assignments
from step_d3_split_dataset import build_dataloaders

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'mamba_data'
RESULTS_DIR = ROOT / 'results_v2'
CKPT_DIR = ROOT / 'checkpoints_v2'
LOG_DIR = ROOT / 'logs_v2'
for d in [RESULTS_DIR, CKPT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 1024]   # 5-seed 公平
BATCH_SIZE = 128
N_EXPERTS = 3
N_EPOCHS = 100
PATIENCE = 20
ZI_WARMUP_EPOCHS = 15
LAMBDA_BCE = 1.0
LAMBDA_GATE_DIV = 0.05
PATCH_LEN = 8     # 每 8 天 = 1 patch
PATCH_STRIDE = 4  # 滑动步长 4,有 50% 重叠
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EXP_ID = 'A20_PatchMamba_ZI_MoE'


# ============================================================
# Patch Tokenizer (1D Conv)
# ============================================================
class PatchTokenizer(nn.Module):
    """把 (B, L, n_env) 序列经 1D Conv patching 得到 (B, n_patches, d_model)"""
    def __init__(self, n_env, d_model, patch_len, stride):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        # 1D Conv: 输入通道 n_env, 输出 d_model
        self.conv = nn.Conv1d(in_channels=n_env, out_channels=d_model,
                              kernel_size=patch_len, stride=stride)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None, lengths=None):
        """x: (B, L, n_env)
        返回: patches (B, n_patches, d_model), new_mask (B, n_patches), new_lengths (B,)
        """
        B, L, _ = x.shape
        # Conv1d 要求 (B, C, L)
        x_t = x.transpose(1, 2)               # (B, n_env, L)
        h = self.conv(x_t)                     # (B, d_model, n_patches)
        h = h.transpose(1, 2)                  # (B, n_patches, d_model)
        h = self.norm(h)
        # 重新算 mask 和 lengths
        n_patches = h.shape[1]
        if mask is not None:
            # 每个 patch 看 patch_len 帧,只要中位帧 valid 就算 valid
            # 简单做法:按 stride 采样 mask
            new_mask = mask[:, ::self.stride][:, :n_patches]
        else:
            new_mask = torch.ones(B, n_patches, device=x.device)
        if lengths is not None:
            new_lengths = ((lengths - self.patch_len) // self.stride + 1).clamp(min=1, max=n_patches)
        else:
            new_lengths = torch.full((B,), n_patches, device=x.device, dtype=torch.long)
        return h, new_mask, new_lengths


# ============================================================
# PatchMamba Backbone (单个专家)
# ============================================================
class PatchMambaExpert(nn.Module):
    """单个 Mamba 专家,输入已是 patch tokens"""
    def __init__(self, d_model, n_layers, d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        # 复用 MambaBackbone 的实现,但 n_env 设为 d_model(已经是 d_model 维)
        # 给一个 identity 输入投影
        from mamba_ssm import Mamba
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'mamba': Mamba(d_model=d_model, d_state=d_state,
                               d_conv=d_conv, expand=expand),
                'norm': nn.LayerNorm(d_model),
                'dropout': nn.Dropout(dropout),
            }) for _ in range(n_layers)
        ])

    def forward(self, x, mask=None, lengths=None):
        """x: (B, n_patches, d_model)"""
        h = x
        for layer in self.layers:
            residual = h
            h = layer['norm'](h)
            h = layer['mamba'](h)
            h = layer['dropout'](h)
            h = h + residual
        return h


# ============================================================
# PatchMoEMamba Backbone (K 个专家)
# ============================================================
class PatchMoEMambaBackbone(nn.Module):
    """Patch tokenizer + K 个 Mamba 专家 + unit-id gating"""
    def __init__(self, n_env, d_model, n_layers, n_experts, n_units,
                 patch_len=8, stride=4, d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        # Patch 共用
        self.tokenizer = PatchTokenizer(n_env, d_model, patch_len, stride)
        # K 个独立专家
        self.experts = nn.ModuleList([
            PatchMambaExpert(d_model, n_layers, d_state, d_conv, expand, dropout)
            for _ in range(n_experts)
        ])
        self.gate = nn.Embedding(n_units, n_experts)
        self.last_gate_weights = None

    def init_gate_from_assignments(self, assignments):
        with torch.no_grad():
            init = torch.zeros(self.gate.num_embeddings, self.n_experts)
            for u, k in assignments.items():
                init[u, k] = 2.0
            self.gate.weight.copy_(init)

    def forward(self, x, mask=None, lengths=None, unit_id=None, **kwargs):
        # Patching
        h_patch, mask_patch, lengths_patch = self.tokenizer(x, mask, lengths)
        # gating
        gate_logits = self.gate(unit_id)
        gate_weights = F.softmax(gate_logits, dim=-1)
        self.last_gate_weights = gate_weights
        # 多专家混合
        h_mix = 0
        for k in range(self.n_experts):
            h_k = self.experts[k](h_patch, mask=mask_patch, lengths=lengths_patch)
            w_k = gate_weights[:, k:k+1].unsqueeze(-1)
            h_mix = h_mix + w_k * h_k
        # 返回 patch-level 表示与对应 mask(供 pooling 用)
        # 但 SiltationModelMoE 期望 (B, L, d) + 原 mask,我们在这里把 patch 表示再返回
        # 需要给外层模型一个新的 mask
        self._patch_mask = mask_patch  # 暂存给外层
        return h_mix

    def gate_entropy_loss(self):
        if self.last_gate_weights is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        marginal = self.last_gate_weights.mean(dim=0)
        ent = -(marginal * (marginal + 1e-8).log()).sum()
        target = torch.log(torch.tensor(float(self.n_experts), device=marginal.device))
        return target - ent


# ============================================================
# 完整模型 (PatchMamba + ZI 双头 + Static FiLM)
# ============================================================
class SiltationModelPatchMoE(nn.Module):
    def __init__(self, n_env=11, n_static=19, n_units=86,
                 d_model=64, n_layers=2, n_experts=3,
                 patch_len=8, stride=4,
                 use_zi=True, use_static_film=True,
                 backbone_kw=None):
        super().__init__()
        self.use_zi = use_zi
        self.use_static_film = use_static_film
        backbone_kw = backbone_kw or {}
        self.backbone = PatchMoEMambaBackbone(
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
        # patch 后的 mask 是 backbone 内部算的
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
# 训练流程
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


def train_one(seed, train_loader, val_loader, test_loader, n_units, n_env,
              assignments, logger):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SiltationModelPatchMoE(
        n_env=n_env, n_static=19, n_units=n_units,
        d_model=64, n_layers=2, n_experts=N_EXPERTS,
        patch_len=PATCH_LEN, stride=PATCH_STRIDE,
        use_zi=True, use_static_film=True,
        backbone_kw=dict(d_state=16, d_conv=4, expand=2, dropout=0.2),
    ).to(DEVICE)
    model.backbone.init_gate_from_assignments(assignments)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Params: {n_params:,}, seed={seed}, patch_len={PATCH_LEN}, stride={PATCH_STRIDE}")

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
    print(f"04i {EXP_ID}: PatchMamba (Conv1D patching) + ZI + MoE (K=3)")
    print(f"5-seed 公平对照,seeds={SEEDS}")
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
    logger.info("=" * 70)
    logger.info(f"开始: {EXP_ID}")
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
                   'config': {'n_experts': N_EXPERTS, 'patch_len': PATCH_LEN,
                              'stride': PATCH_STRIDE, 'n_seeds': len(SEEDS),
                              'all_seeds': SEEDS,
                              'note': 'PatchMamba inspired by C-Mamba, TSMamba 2025'},
                   'all_seeds': all_seed_metrics, 'mean': mean, 'std': std,
                   'elapsed_sec': elapsed}
        if len(all_preds) >= 2:
            ens = np.mean(np.stack(all_preds), axis=0)
            test_raw = np.concatenate([b['y_raw'].numpy() for b in test_loader])
            ens_m = compute_metrics(test_raw, ens, test_raw == 0)
            logger.info(f"  >>> Ensemble: R²={ens_m['r2']:.4f}, Zero-MAE={ens_m['mae_zero']:.1f}")
            summary['ensemble'] = ens_m
            # 3-seed 也算
            if len(all_preds) >= 3:
                ens_3 = np.mean(np.stack(all_preds[:3]), axis=0)
                ens_3_m = compute_metrics(test_raw, ens_3, test_raw == 0)
                summary['ensemble_3seed'] = ens_3_m
                logger.info(f"  >>> 3-Seed Ensemble: R²={ens_3_m['r2']:.4f}")
        with open(result_path, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"\n  >>> {EXP_ID}: R²={mean['r2']:.4f}±{std['r2']:.4f}, "
                    f"耗时 {elapsed/60:.1f} 分钟")
    print(f"全部完成,总耗时 {elapsed/3600:.2f} 小时")


if __name__ == '__main__':
    main()
