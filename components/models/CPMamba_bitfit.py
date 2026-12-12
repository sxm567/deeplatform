from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

from utils.layers.Embed import PositionalEmbedding
from core.register.registryhub import R


class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate):
        super().__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):
        out = self.in_linear(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.out_linear(out)
        out = self.ln(self.dropout(out) + x)
        return out


class _ResidualMambaBlock(nn.Module):
    def __init__(
        self, d_model: int, d_state: int, d_conv: int, expand: int, dropout: float
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mamba(self.norm(x)))


@R.model.register('CPMamba_bitfit')
class Model(nn.Module):
    









    def __init__(self, d_ff=256, d_model=192, charge_discharge_length=300,
                 dropout=0.05, e_layers=12, d_layers=2, output_num=1,
                 mamba_layers=6, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.drop_rate = float(dropout)
        self.e_layers = int(e_layers)

        self.charge_discharge_length = int(
            charge_discharge_length
        )
        self.output_num = int(output_num)

        if mamba_layers is None:
            mamba_layers = max(1, int(d_layers))
        self.mamba_layers = int(mamba_layers)
        self.mamba_d_state = int(mamba_d_state)
        self.mamba_d_conv = int(mamba_d_conv)
        self.mamba_expand = int(mamba_expand)

        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        self.intra_mlp = nn.ModuleList(
            [
                MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate)
                for _ in range(self.e_layers)
            ]
        )

        self.pe = PositionalEmbedding(self.d_model)
        self.blocks = nn.ModuleList(
            [
                _ResidualMambaBlock(
                    d_model=self.d_model,
                    d_state=self.mamba_d_state,
                    d_conv=self.mamba_d_conv,
                    expand=self.mamba_expand,
                    dropout=self.drop_rate,
                )
                for _ in range(self.mamba_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.projection = nn.Linear(self.d_model, self.output_num)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        compatible_state = OrderedDict(state_dict)
        metadata = getattr(state_dict, "_metadata", None)
        if metadata is not None:
            compatible_state._metadata = deepcopy(metadata)
        return super().load_state_dict(compatible_state, strict=strict, **kwargs)

    def get_trainable_params(self):
        
        return [p for p in self.parameters() if p.requires_grad]
    

    @staticmethod
    def _gather_last_valid(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(dim=1).to(dtype=torch.long)
        last_idx = (lengths - 1).clamp(min=0)
        batch_idx = torch.arange(x.shape[0], device=x.device)
        return x[batch_idx, last_idx]

    def forward(
        self, cycle_curve_data, curve_attn_mask, return_embedding: bool = False
    ):
        
        x = self.intra_flatten(cycle_curve_data)
        x = self.intra_embed(x)
        for block in self.intra_mlp:
            x = block(x)

        
        x = self.pe(x) + x
        x = x * curve_attn_mask.unsqueeze(-1)

        
        for block in self.blocks:
            x = block(x)
            x = x * curve_attn_mask.unsqueeze(-1)

        x = self.final_norm(x)
        embedding = self._gather_last_valid(x, curve_attn_mask)
        preds = self.projection(embedding)
        if return_embedding:
            return preds, embedding
        return preds
