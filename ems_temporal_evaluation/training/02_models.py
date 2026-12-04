"""
========================================================================
02_models.py  v2  (修复版)
========================================================================
相对 v1 的关键变化:
  ★ 1. MambaBackbone:双向扫描修复 padding 污染问题(用真实长度翻转)
       + 暴露 d_state / d_conv / expand 超参,不再硬编码 d_state=8
       + 输入端 FiLM 注入 (PG 通过这里改变 Mamba 的 Δ/B/C 选择性)
  ★ 2. PGModule v2:
       - 真正注入 Mamba 内部 (在 input projection 后用 prototype-routed FiLM)
       - 跨 backbone 通用 (LSTM/TF/PatchTST 也能注入,使跨架构对照公平)
       - 支持 response-signature 初始化,而不是静态特征前 2 维
       - 加上 entropy 正则,防止 prototype 塌缩到单一
  ★ 3. SiltationModel:
       - 静态特征通过 FiLM 调制 (而不只是拼接) → 真正参与时序处理
       - 兼容 v1 的接口 (use_zi / use_pg) 不变,可直接替换
  ★ 4. MultiScaleMambaBackbone:新增多尺度变体,用于扩窗口实验

变体对应关系(保持不变):
  M3 (LSTM)         = SiltationModel(backbone='lstm',         use_zi=False, use_pg=False)
  M7 = A1 (Mamba)   = SiltationModel(backbone='mamba',        use_zi=False, use_pg=False)
  A4 = C4 (full)    = SiltationModel(backbone='mamba',        use_zi=True,  use_pg=True)
  M7+ (新增可选)    = SiltationModel(backbone='mamba_ms',     use_zi=True,  use_pg=True)  # 多尺度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================================================================
# Utility: reverse along time with per-sample real lengths
# ========================================================================
def reverse_with_lengths(x, lengths):
    """对 (B, L, D) 张量按每条样本的真实长度 lengths[i] 在时间维做反转,
    确保反向扫描的有效部分还是有效部分(不污染 padding)。
    pad 部分保持在尾部不变。
    """
    B, L, D = x.shape
    out = x.clone()
    for i in range(B):
        Li = int(lengths[i].item())
        if Li > 1:
            out[i, :Li] = x[i, :Li].flip(dims=[0])
    return out


# ========================================================================
# 1. 时序骨干 (5 种)
# ========================================================================

class MambaBackbone(nn.Module):
    """双向 Mamba (v2 修复版).

    主要修复:
      1. 反向扫描用 reverse_with_lengths(x, real_len) 而非 x.flip(),
         保证反向 SSM 的初始状态读到的是真实数据而不是 padding
      2. d_state / d_conv / expand 全部成超参(v1 里写死了 d_state=8)
      3. 在 input projection 后开放 FiLM 接口,
         PG 模块可以注入 unit-specific affine 改变 Mamba 内部的 Δ/B/C 选择性
         (因为 Δ, B, C 都是 x 的函数,改 x 就等价于改这些参数)
    """
    def __init__(self, n_env=11, d_model=64, n_layers=2,
                 d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError:
            raise ImportError("Install mamba-ssm: pip install mamba-ssm causal-conv1d")
        self.n_layers = n_layers
        self.d_model = d_model
        self.input_proj = nn.Linear(n_env, d_model)
        self.norm_in = nn.LayerNorm(d_model)
        self.fwd_blocks = nn.ModuleList([
            Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers)
        ])
        self.bwd_blocks = nn.ModuleList([
            Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers)
        ])
        self.merge = nn.ModuleList([
            nn.Linear(d_model * 2, d_model) for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, lengths=None,
                input_gate=None, input_bias=None,
                layer_gates=None, layer_biases=None):
        """
        x: (B, L, n_env)
        mask: (B, L) 1=有效, 0=padding
        lengths: (B,) 每条样本的实际长度. 缺失时从 mask 推断
        input_gate/bias: (B, d_model)  PG 在输入投影后注入的 FiLM 参数
        layer_gates/biases: list of (B, d_model)  每层 block 输出后注入 (v1 兼容)
        """
        if lengths is None and mask is not None:
            lengths = mask.sum(dim=1).long()
        elif lengths is None:
            lengths = torch.full((x.size(0),), x.size(1),
                                  dtype=torch.long, device=x.device)

        if mask is not None:
            x = x * mask.unsqueeze(-1)
        h = self.norm_in(self.input_proj(x))

        # ★ PG 关键注入点:input projection 后做 FiLM
        # 这样后续 Mamba block 的 Δ(h), B(h), C(h) 全部都依赖 unit-specific 的 h
        if input_gate is not None and input_bias is not None:
            g = torch.tanh(input_gate).unsqueeze(1)  # (B, 1, d)
            b = input_bias.unsqueeze(1)
            h = h * (1 + g) + b
            if mask is not None:
                h = h * mask.unsqueeze(-1)

        for i in range(self.n_layers):
            h_n = self.norms[i](h)
            fwd_out = self.fwd_blocks[i](h_n)
            # ★ 反向扫描用真实长度翻转,杜绝 padding 污染
            h_rev = reverse_with_lengths(h_n, lengths)
            bwd_rev = self.bwd_blocks[i](h_rev)
            bwd_out = reverse_with_lengths(bwd_rev, lengths)
            block_out = self.merge[i](torch.cat([fwd_out, bwd_out], dim=-1))
            block_out = self.dropout(block_out)
            if mask is not None:
                block_out = block_out * mask.unsqueeze(-1)
            # 兼容旧的层级注入接口
            if layer_gates is not None and layer_biases is not None:
                g = layer_gates[i].unsqueeze(1)
                b = layer_biases[i].unsqueeze(1)
                block_out = block_out * (1 + g) + b
            h = h + block_out
        return h


"""
A5 修复补丁: MultiScaleMambaBackbone 类替换
==================================================================
打开 02_models.py,找到 class MultiScaleMambaBackbone(nn.Module): 这一行,
从这一行开始到 def get_backbone 之前,全部删掉,
替换为下面的完整版本。

修复要点:
  1. 在分支前对 input_gate/bias 做线性投影到 d_half (48 维)
  2. 短/长分支各自有独立的投影层 (gate_short/long, bias_short/long)
  3. 这样 PG 注入仍然真正注入到 SSM 选择性参数,且分支可独立学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleMambaBackbone(nn.Module):
    """多尺度 Mamba (修复版)

    设计:
      - 短分支:最近 14 天原始日序列 (尾部) → 用 d_half 维 Mamba 捕捉近期事件
      - 长分支:整段按 7 天聚合 (mean/std/max,3 倍特征) → 减少长度,捕捉累积
      - 两分支 pooled 后 concat → 拼回 d_model

    PG 注入:外层传入的 input_gate/bias 是 d_model 维 (96),
    内部各分支期望 d_half 维 (48),所以需要两个独立的投影层。
    """
    def __init__(self, n_env=11, d_model=64, n_layers=2,
                 d_state=16, d_conv=4, expand=2, dropout=0.2,
                 short_days=14, agg_days=7):
        super().__init__()
        self.short_days = short_days
        self.agg_days = agg_days
        self.d_model = d_model
        d_half = d_model // 2
        self.d_half = d_half

        # 两个分支
        self.short_branch = MambaBackbone(
            n_env=n_env, d_model=d_half, n_layers=n_layers,
            d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout)
        self.long_branch = MambaBackbone(
            n_env=n_env * 3, d_model=d_half, n_layers=n_layers,
            d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout)

        # ★ 修复关键:把外部 d_model 维的 PG input_gate/bias 投影到 d_half 维
        self.gate_proj_short = nn.Linear(d_model, d_half)
        self.bias_proj_short = nn.Linear(d_model, d_half)
        self.gate_proj_long = nn.Linear(d_model, d_half)
        self.bias_proj_long = nn.Linear(d_model, d_half)

    def _aggregate_long(self, x, mask):
        """把 (B, L, D) 按 agg_days 滑动窗口聚合到 (B, L//agg_days, 3*D)"""
        B, L, D = x.shape
        ag = self.agg_days
        n_chunks = L // ag
        x_trim = x[:, :n_chunks * ag]
        mask_trim = mask[:, :n_chunks * ag] if mask is not None else None
        x_re = x_trim.view(B, n_chunks, ag, D)
        if mask_trim is not None:
            m_re = mask_trim.view(B, n_chunks, ag).unsqueeze(-1)
            denom = m_re.sum(dim=2).clamp(min=1)
            mean = (x_re * m_re).sum(dim=2) / denom
            sq = ((x_re - mean.unsqueeze(2))**2 * m_re).sum(dim=2) / denom
            std = sq.sqrt()
            x_for_max = x_re.masked_fill(m_re < 0.5, float('-inf'))
            max_v = x_for_max.max(dim=2).values
            max_v = torch.where(torch.isinf(max_v), torch.zeros_like(max_v), max_v)
            chunk_mask = (m_re.sum(dim=2).squeeze(-1) > 0).float()
        else:
            mean = x_re.mean(dim=2)
            std = x_re.std(dim=2)
            max_v = x_re.max(dim=2).values
            chunk_mask = torch.ones(B, n_chunks, device=x.device)
        out = torch.cat([mean, std, max_v], dim=-1)
        chunk_lengths = chunk_mask.sum(dim=1).long().clamp(min=1)
        return out, chunk_mask, chunk_lengths

    def forward(self, x, mask=None, lengths=None,
                input_gate=None, input_bias=None,
                layer_gates=None, layer_biases=None):
        if lengths is None and mask is not None:
            lengths = mask.sum(dim=1).long()
        elif lengths is None:
            lengths = torch.full((x.size(0),), x.size(1),
                                  dtype=torch.long, device=x.device)
        B, L, D = x.shape
        s = self.short_days

        # 短分支:取最近 short_days 天 (左对齐)
        x_short = torch.zeros(B, s, D, device=x.device, dtype=x.dtype)
        mask_short = torch.zeros(B, s, device=x.device,
                                  dtype=mask.dtype if mask is not None else x.dtype)
        for i in range(B):
            Li = int(lengths[i].item())
            n_take = min(s, Li)
            if n_take > 0:
                x_short[i, :n_take] = x[i, Li - n_take:Li]
                if mask is not None:
                    mask_short[i, :n_take] = mask[i, Li - n_take:Li]
                else:
                    mask_short[i, :n_take] = 1.0

        # 长分支:整段聚合
        x_long, mask_long, lengths_long = self._aggregate_long(
            x, mask if mask is not None else torch.ones(B, L, device=x.device))

        # ★ 修复:PG input_gate/bias 投影到分支维度
        if input_gate is not None and input_bias is not None:
            ig_s = self.gate_proj_short(input_gate)
            ib_s = self.bias_proj_short(input_bias)
            ig_l = self.gate_proj_long(input_gate)
            ib_l = self.bias_proj_long(input_bias)
        else:
            ig_s = ib_s = ig_l = ib_l = None

        # 两分支独立 forward (现在尺寸匹配)
        h_short = self.short_branch(
            x_short, mask=mask_short,
            input_gate=ig_s, input_bias=ib_s)
        h_long = self.long_branch(
            x_long, mask=mask_long,
            input_gate=ig_l, input_bias=ib_l)

        # pool 两分支
        m3_s = mask_short.unsqueeze(-1)
        pool_s = (h_short * m3_s).sum(1) / (m3_s.sum(1) + 1e-6)
        m3_l = mask_long.unsqueeze(-1)
        pool_l = (h_long * m3_l).sum(1) / (m3_l.sum(1) + 1e-6)

        # 重新装成 (B, L, d_model)
        ctx = torch.cat([pool_s, pool_l], dim=-1).unsqueeze(1).expand(B, L, self.d_model)
        return ctx


class LSTMBackbone(nn.Module):
    def __init__(self, n_env=11, d_model=64, n_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.input_proj = nn.Linear(n_env, d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=n_layers,
                            batch_first=True, bidirectional=False,
                            dropout=dropout if n_layers > 1 else 0)

    def forward(self, x, mask=None, lengths=None,
                input_gate=None, input_bias=None,
                layer_gates=None, layer_biases=None):
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        h = self.input_proj(x)
        if input_gate is not None and input_bias is not None:
            g = torch.tanh(input_gate).unsqueeze(1)
            b = input_bias.unsqueeze(1)
            h = h * (1 + g) + b
            if mask is not None:
                h = h * mask.unsqueeze(-1)
        # pack 处理变长以避免 padding 污染
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
            packed_out, _ = self.lstm(packed)
            h_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=h.size(1))
        else:
            h_out, _ = self.lstm(h)
        if mask is not None:
            h_out = h_out * mask.unsqueeze(-1)
        return h_out


class TransformerBackbone(nn.Module):
    def __init__(self, n_env=11, d_model=64, n_layers=2, n_heads=4,
                 dropout=0.1, max_len=400):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.input_proj = nn.Linear(n_env, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation='gelu', norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)

    def forward(self, x, mask=None, lengths=None,
                input_gate=None, input_bias=None,
                layer_gates=None, layer_biases=None):
        B, L, _ = x.shape
        h = self.input_proj(x) + self.pos_emb[:, :L]
        if input_gate is not None and input_bias is not None:
            g = torch.tanh(input_gate).unsqueeze(1)
            b = input_bias.unsqueeze(1)
            h = h * (1 + g) + b
        if mask is not None:
            key_pad = (mask < 0.5)
            all_pad = key_pad.all(dim=1)
            if all_pad.any():
                key_pad[all_pad, 0] = False
            h = self.encoder(h, src_key_padding_mask=key_pad)
        else:
            h = self.encoder(h)
        return h


class PatchTSTBackbone(nn.Module):
    def __init__(self, n_env=11, d_model=64, n_layers=2, n_heads=4,
                 patch_size=8, dropout=0.1, max_patches=60):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.patch_size = patch_size
        self.patch_proj = nn.Linear(n_env * patch_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_patches, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation='gelu', norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)

    def forward(self, x, mask=None, lengths=None,
                input_gate=None, input_bias=None,
                layer_gates=None, layer_biases=None):
        B, L, D = x.shape
        pad = (self.patch_size - L % self.patch_size) % self.patch_size
        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad))
        x_p = x.view(B, -1, self.patch_size * D)
        h = self.patch_proj(x_p)
        if input_gate is not None and input_bias is not None:
            g = torch.tanh(input_gate).unsqueeze(1)
            b = input_bias.unsqueeze(1)
            h = h * (1 + g) + b
        n_patch = h.shape[1]
        h = h + self.pos_emb[:, :n_patch]
        h = self.encoder(h)
        h = h.repeat_interleave(self.patch_size, dim=1)[:, :L]
        return h


class ITransformerBackbone(nn.Module):
    """变量为 token,在变量维度做注意力。"""
    def __init__(self, n_env=11, d_model=64, n_layers=2, n_heads=4,
                 max_len=90, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_env = n_env
        self.max_len = max_len
        self.var_proj = nn.Linear(max_len, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation='gelu', norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.out_proj = nn.Linear(d_model * n_env, d_model)
        self.expand_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None, lengths=None,
                input_gate=None, input_bias=None,
                layer_gates=None, layer_biases=None):
        B, L, V = x.shape
        if L < self.max_len:
            x = F.pad(x, (0, 0, 0, self.max_len - L))
        else:
            x = x[:, :self.max_len]
        x_var = x.transpose(1, 2)
        h = self.var_proj(x_var)
        if input_gate is not None and input_bias is not None:
            g = torch.tanh(input_gate).unsqueeze(1)
            b = input_bias.unsqueeze(1)
            h = h * (1 + g) + b
        h = self.encoder(h)
        ctx = self.out_proj(h.flatten(1))
        ctx_seq = self.expand_proj(ctx).unsqueeze(1).expand(B, L, self.d_model)
        return ctx_seq


def get_backbone(name, n_env=11, d_model=64, n_layers=2, **kw):
    name = name.lower()
    if name == 'mamba':
        return MambaBackbone(n_env=n_env, d_model=d_model, n_layers=n_layers, **kw)
    elif name == 'mamba_ms':
        return MultiScaleMambaBackbone(n_env=n_env, d_model=d_model, n_layers=n_layers, **kw)
    elif name == 'lstm':
        return LSTMBackbone(n_env=n_env, d_model=d_model, n_layers=n_layers)
    elif name == 'transformer':
        return TransformerBackbone(n_env=n_env, d_model=d_model, n_layers=n_layers)
    elif name == 'patchtst':
        return PatchTSTBackbone(n_env=n_env, d_model=d_model, n_layers=n_layers)
    elif name == 'itransformer':
        return ITransformerBackbone(n_env=n_env, d_model=d_model, n_layers=n_layers)
    else:
        raise ValueError(f"Unknown backbone: {name}")


# ========================================================================
# 2. PG-Mamba v2 模块 (响应原型驱动参数生成)
# ========================================================================

class PGModule(nn.Module):
    """v2 重要升级:
       1. 暴露 input-side FiLM 参数 (input_gate, input_bias)
          → 这些被注入到 backbone 的 input projection 后,
          直接影响 Mamba 内部 Δ/B/C 的输入,等价于条件化 SSM 选择性参数
       2. 跨 backbone 通用 (LSTM/TF/PT 都用同一套机制注入)
       3. 提供 entropy 正则用于训练时防 prototype 塌缩
       4. response_init 接口:用响应签名 (而不是静态特征) 做 K-means
    """
    def __init__(self, n_units, d_model, n_layers=2, n_prototypes=3,
                 init_assignments=None):
        super().__init__()
        self.n_units = n_units
        self.n_prototypes = n_prototypes
        self.n_layers = n_layers
        self.d_model = d_model

        # ★ 关键:input-side prototype params (PG 真正注入点)
        self.proto_input_gates = nn.Parameter(
            torch.randn(n_prototypes, d_model) * 0.02)
        self.proto_input_biases = nn.Parameter(
            torch.randn(n_prototypes, d_model) * 0.02)
        # 层级 (备用,可选)
        self.proto_layer_gates = nn.Parameter(
            torch.randn(n_prototypes, n_layers, d_model) * 0.02)
        self.proto_layer_biases = nn.Parameter(
            torch.randn(n_prototypes, n_layers, d_model) * 0.02)
        # 输出端 (用于和静态特征的最终融合)
        self.proto_out_gates = nn.Parameter(
            torch.randn(n_prototypes, d_model) * 0.05)
        self.proto_out_biases = nn.Parameter(
            torch.randn(n_prototypes, d_model) * 0.05)

        if init_assignments is not None:
            init_logits = torch.zeros(n_units, n_prototypes)
            for u, p in init_assignments.items():
                init_logits[u, p] = 2.0
            self.unit_to_proto_logits = nn.Parameter(init_logits)
        else:
            self.unit_to_proto_logits = nn.Parameter(
                torch.randn(n_units, n_prototypes) * 0.1)

    def get_assignment(self, unit_id):
        """unit_id: (B,)  返回 (B, K) softmax 权重"""
        return F.softmax(self.unit_to_proto_logits[unit_id], dim=-1)

    def get_input_params(self, unit_id):
        """生成 backbone input projection 后的 FiLM 参数。
        返回 (input_gate, input_bias), 每个形状 (B, d_model)"""
        w = self.get_assignment(unit_id)
        gate = w @ self.proto_input_gates
        bias = w @ self.proto_input_biases
        return gate, bias, w

    def get_layer_params(self, unit_id):
        w = self.get_assignment(unit_id)
        gates = torch.einsum('bk,kld->bld', w, self.proto_layer_gates)
        biases = torch.einsum('bk,kld->bld', w, self.proto_layer_biases)
        layer_gates = [torch.tanh(gates[:, i]) for i in range(self.n_layers)]
        layer_biases = [biases[:, i] for i in range(self.n_layers)]
        return layer_gates, layer_biases

    def get_output_modulation(self, pooled, unit_id):
        w = self.get_assignment(unit_id)
        gate = torch.tanh(w @ self.proto_out_gates)
        bias = w @ self.proto_out_biases
        return pooled * (1 + gate), bias

    def entropy_loss(self):
        """所有 unit 的分配熵的平均(用作正则,防止所有 unit 分到同一 prototype)。
        注意:这是负熵 (entropy 越大越好,所以 loss 是 -entropy)
        但保持 minimize loss 的语义,我们 minimize 的是 -entropy
        """
        w_all = F.softmax(self.unit_to_proto_logits, dim=-1)  # (N, K)
        ent_per_unit = -(w_all * (w_all + 1e-8).log()).sum(dim=-1)  # (N,)
        # 多样性损失:希望"全体 unit 在 K 个 prototype 上的边际分布"接近均匀
        marginal = w_all.mean(dim=0)  # (K,)
        margin_ent = -(marginal * (marginal + 1e-8).log()).sum()
        target = torch.log(torch.tensor(float(self.n_prototypes)))
        return target - margin_ent  # ≥ 0, 越小越平衡


# ========================================================================
# 3. 静态特征 FiLM 调制器 (新增)
# ========================================================================

class StaticFiLM(nn.Module):
    """把 19 维静态特征 (含 prev_va 等) 转化为对 Mamba 上下文的 FiLM 调制。
    让静态特征参与时序处理而不是事后拼接,缩短与 XGBoost 在静态特征利用上的差距。
    """
    def __init__(self, n_static, d_model, dropout=0.2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(n_static, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model * 2),
        )
        self.d_model = d_model

    def forward(self, pooled, static):
        film = self.proj(static)
        gamma, beta = film.chunk(2, dim=-1)
        return pooled * (1 + torch.tanh(gamma)) + beta


# ========================================================================
# 4. 统一模型类 (v2)
# ========================================================================

class SiltationModel(nn.Module):
    """v2 统一模型。接口和 v1 完全兼容。
    新增功能(向后兼容):
      - use_static_film:静态特征用 FiLM 调制 pooled context (默认 True)
      - pg_inject_mode:'input' (默认,真正注入 SSM) / 'layer' (旧 v1 风格) / 'both'
    """

    def __init__(self, backbone='mamba', n_env=11, n_static=19, n_units=86,
                 d_model=64, n_layers=2, use_zi=False, use_pg=False,
                 n_prototypes=3, proto_init=None,
                 use_static_film=True, pg_inject_mode='input',
                 backbone_kw=None):
        super().__init__()
        self.backbone_name = backbone
        self.use_zi = use_zi
        self.use_pg = use_pg
        self.use_static_film = use_static_film
        self.pg_inject_mode = pg_inject_mode

        backbone_kw = backbone_kw or {}
        self.backbone = get_backbone(backbone, n_env=n_env,
                                     d_model=d_model, n_layers=n_layers,
                                     **backbone_kw)

        if use_pg:
            self.pg = PGModule(n_units, d_model, n_layers=n_layers,
                               n_prototypes=n_prototypes,
                               init_assignments=proto_init)
        else:
            self.unit_emb = nn.Embedding(n_units, d_model)

        # 静态特征
        self.static_proj = nn.Sequential(
            nn.Linear(n_static, d_model),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model),
        )
        if use_static_film:
            self.static_film = StaticFiLM(n_static, d_model)

        # 融合
        fusion_dim = d_model * 3
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, d_model),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.LayerNorm(d_model),
        )

        # 输出头
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(d_model, 1),
        )
        if use_zi:
            self.cls_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.SiLU(),
                nn.Dropout(0.3),
                nn.Linear(d_model, 1),
            )

    def forward(self, env_seq, mask, static, unit_id, lengths=None):
        # 1. PG 参数生成
        input_gate = input_bias = None
        layer_gates = layer_biases = None
        if self.use_pg:
            if self.pg_inject_mode in ('input', 'both'):
                input_gate, input_bias, _ = self.pg.get_input_params(unit_id)
            if self.pg_inject_mode in ('layer', 'both'):
                layer_gates, layer_biases = self.pg.get_layer_params(unit_id)

        # 2. backbone forward
        h = self.backbone(env_seq, mask=mask, lengths=lengths,
                          input_gate=input_gate, input_bias=input_bias,
                          layer_gates=layer_gates, layer_biases=layer_biases)

        # 3. 池化
        m3 = mask.unsqueeze(-1)
        pooled = (h * m3).sum(1) / (m3.sum(1) + 1e-6)

        # 4. 空间表示
        if self.use_pg:
            pooled, spatial = self.pg.get_output_modulation(pooled, unit_id)
        else:
            spatial = self.unit_emb(unit_id)

        # 5. 静态 FiLM (新增):让静态特征调制 pooled
        if self.use_static_film:
            pooled = self.static_film(pooled, static)

        # 6. 静态特征 + 融合 + 输出
        static_h = self.static_proj(static)
        fused = torch.cat([pooled, spatial, static_h], dim=-1)
        z = self.fusion(fused)
        reg = self.reg_head(z).squeeze(-1)
        if self.use_zi:
            zero_logit = self.cls_head(z).squeeze(-1)
            return reg, zero_logit
        return reg, None


if __name__ == '__main__':
    print("Testing models v2...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    B, L = 4, 30
    env = torch.randn(B, 90, 11).to(device)
    mask = torch.zeros(B, 90).to(device)
    for i in range(B):
        mask[i, :L + i] = 1.0
    stat = torch.randn(B, 19).to(device)
    uid = torch.randint(0, 86, (B,)).to(device)
    # 测试主要变体
    for bb in ['lstm', 'transformer', 'patchtst', 'itransformer']:
        for use_zi, use_pg in [(False, False), (True, True)]:
            model = SiltationModel(backbone=bb, n_env=11, n_static=19, n_units=86,
                                   use_zi=use_zi, use_pg=use_pg).to(device)
            reg, cls = model(env, mask, stat, uid)
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  {bb:14s} ZI={use_zi} PG={use_pg}: "
                  f"reg={reg.shape}, params={n_params:,}")
    print("✓ Non-mamba OK")