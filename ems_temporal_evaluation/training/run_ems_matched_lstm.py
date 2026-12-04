"""Run the EMS patch MoE comparison with only its expert sequence blocks replaced."""

from torch import nn

import run_ablation as runner


class PatchLSTMExpert(nn.Module):
    """Use causal LSTM blocks inside the existing pre-norm residual structure."""

    def __init__(self, d_model, n_layers, d_state=16, d_conv=4, expand=2, dropout=0.2):
        super().__init__()
        # Retain the expert factory signature. The SSM-only dimensions are unused.
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": nn.LayerNorm(d_model),
                "lstm": nn.LSTM(d_model, d_model, batch_first=True),
                "dropout": nn.Dropout(dropout),
            })
            for _ in range(n_layers)
        ])

    def forward(self, x, mask=None, lengths=None):
        # As in the Mamba expert, pooling applies the mask after sequence processing.
        h = x
        for layer in self.layers:
            encoded, _ = layer["lstm"](layer["norm"](h))
            h = h + layer["dropout"](encoded)
        return h


if __name__ == "__main__":
    runner.a22.PatchMambaExpert = PatchLSTMExpert
    runner.VARIANTS = ("lstm_matched",)
    runner.main()
