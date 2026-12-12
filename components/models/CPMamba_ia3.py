from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

from utils.layers.Embed import PositionalEmbedding
from core.register.registryhub import R


class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate, use_ia3=False):
        super().__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)
        
        
        self.use_ia3 = use_ia3
        if use_ia3:
            
            self.ia3_scale_in = nn.Parameter(torch.ones(hidden_dim))
            self.ia3_scale_out = nn.Parameter(torch.ones(out_dim))

    def forward(self, x):
        out = self.in_linear(x)
        if self.use_ia3:
            out = out * self.ia3_scale_in
        out = F.relu(out)
        out = self.dropout(out)
        out = self.out_linear(out)
        if self.use_ia3:
            out = out * self.ia3_scale_out
        out = self.ln(self.dropout(out) + x)
        return out


class IA3ScaledLinear(nn.Module):
    
    def __init__(self, linear_layer, use_ia3=False):
        super().__init__()
        self.linear = linear_layer
        self.use_ia3 = use_ia3
        if use_ia3:
            
            self.ia3_scale = nn.Parameter(torch.ones(linear_layer.out_features))
        
    def forward(self, x):
        out = self.linear(x)
        if self.use_ia3:
            out = out * self.ia3_scale
        return out


class _ResidualMambaBlock(nn.Module):
    def __init__(
        self, d_model: int, d_state: int, d_conv: int, expand: int, dropout: float,
        use_ia3: bool = False
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.dropout = nn.Dropout(dropout)
        
        
        self.use_ia3 = use_ia3
        if use_ia3:
            self.ia3_scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x + self.dropout(self.mamba(self.norm(x)))
        if self.use_ia3:
            out = out * self.ia3_scale
        return out


@R.model.register('CPMamba_ia3')
class Model(nn.Module):
    






    def __init__(self, d_ff=256, d_model=192, charge_discharge_length=300,
                 dropout=0.05, e_layers=12, d_layers=2, output_num=1,
                 mamba_layers=6, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2, use_ia3=False, freeze_base_model=False):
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

        self.use_ia3 = use_ia3

        
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        
        
        if use_ia3:
            self.intra_embed_ia3 = IA3ScaledLinear(self.intra_embed, use_ia3=True)
        else:
            self.intra_embed_ia3 = self.intra_embed

        self.intra_mlp = nn.ModuleList(
            [
                MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate, use_ia3=use_ia3)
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
                    use_ia3=use_ia3,
                )
                for _ in range(self.mamba_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.projection = nn.Linear(self.d_model, self.output_num)
        
        
        if use_ia3:
            self.projection_ia3 = IA3ScaledLinear(self.projection, use_ia3=True)
        else:
            self.projection_ia3 = self.projection

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        compatible_state = OrderedDict(state_dict)
        metadata = getattr(state_dict, "_metadata", None)
        if metadata is not None:
            compatible_state._metadata = deepcopy(metadata)

        current_state = self.state_dict()
        for base_name, wrapper_name in (
            ("intra_embed", "intra_embed_ia3"),
            ("projection", "projection_ia3"),
        ):
            wrapper = getattr(self, wrapper_name)
            alias_name = (
                f"{wrapper_name}.linear"
                if isinstance(wrapper, IA3ScaledLinear)
                else wrapper_name
            )
            for parameter_name in ("weight", "bias"):
                base_key = f"{base_name}.{parameter_name}"
                alias_key = f"{alias_name}.{parameter_name}"
                if alias_key in current_state and alias_key not in compatible_state:
                    if base_key in compatible_state:
                        compatible_state[alias_key] = compatible_state[base_key]
                if base_key not in compatible_state and alias_key in compatible_state:
                    compatible_state[base_key] = compatible_state[alias_key]
            if metadata is not None:
                if alias_name not in compatible_state._metadata and base_name in metadata:
                    compatible_state._metadata[alias_name] = deepcopy(metadata[base_name])
                if base_name not in compatible_state._metadata and alias_name in metadata:
                    compatible_state._metadata[base_name] = deepcopy(metadata[alias_name])

        for name, _ in self.named_parameters():
            if name.rsplit(".", 1)[-1] in {
                "ia3_scale", "ia3_scale_in", "ia3_scale_out"
            } and name not in compatible_state:
                compatible_state[name] = current_state[name]

        return super().load_state_dict(compatible_state, strict=strict, **kwargs)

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
        x = self.intra_embed_ia3(x)
        for block in self.intra_mlp:
            x = block(x)

        
        x = self.pe(x) + x
        x = x * curve_attn_mask.unsqueeze(-1)

        
        for block in self.blocks:
            x = block(x)
            x = x * curve_attn_mask.unsqueeze(-1)

        x = self.final_norm(x)
        embedding = self._gather_last_valid(x, curve_attn_mask)
        preds = self.projection_ia3(embedding)
        if return_embedding:
            return preds, embedding
        return preds
