from collections import OrderedDict
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.layers.Autoformer_EncDec import series_decomp
from core.register.registryhub import R


class Adapter(nn.Module):
    def __init__(self, d_model, adapter_dim=8, dropout=0.1):
        super().__init__()
        self.down_proj = nn.Linear(d_model, adapter_dim)
        self.up_proj = nn.Linear(adapter_dim, d_model)
        self.activation = F.gelu
        self.dropout = nn.Dropout(dropout)

        
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)
        
        nn.init.normal_(self.down_proj.weight, std=1e-3)
        nn.init.zeros_(self.down_proj.bias)

    def forward(self, x):
        h = self.down_proj(x)
        h = self.activation(h)
        h = self.dropout(h)
        h = self.up_proj(h)
        return h  


class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate, use_adapter=False, adapter_dim=8):
        super(MLPBlock, self).__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

        self.use_adapter = use_adapter
        if self.use_adapter:
            
            adapter_drop = max(drop_rate, 0.1)
            self.adapter = Adapter(out_dim, adapter_dim, adapter_drop)

    def forward(self, x):
        residual = x
        out = self.in_linear(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.out_linear(out)

        if self.use_adapter:
            out = out + self.adapter(out)

        out = self.ln(self.dropout(out) + residual)
        return out


@R.model.register('CPMLP_adapter')
class Model(nn.Module):
    def __init__(self, d_ff=256, d_model=128, charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0, e_layers=4, d_layers=2,
                 use_adapter=False, adapter_dim=8, freeze_base_model=True):
        super(Model, self).__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers
        self.d_layers = d_layers

        
        self.use_adapter = use_adapter
        self.adapter_dim = adapter_dim

        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)

        self.intra_MLP = nn.ModuleList([
            MLPBlock(
                self.d_model,
                self.d_ff,
                self.d_model,
                self.drop_rate,
                use_adapter=self.use_adapter,
                adapter_dim=self.adapter_dim
            ) for _ in range(e_layers)
        ])

        self.inter_flatten = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(self.early_cycle_threshold * self.d_model, self.d_model)
        )

        self.inter_MLP = nn.ModuleList([
            MLPBlock(
                self.d_model,
                self.d_ff,
                self.d_model,
                self.drop_rate,
                use_adapter=self.use_adapter,
                adapter_dim=self.adapter_dim
            ) for _ in range(d_layers)
        ])

        self.head_output = nn.Linear(self.d_model, 1)




    def load_state_dict(self, state_dict, strict=True, **kwargs):
        compatible_state = OrderedDict(state_dict)
        if hasattr(state_dict, "_metadata"):
            compatible_state._metadata = deepcopy(state_dict._metadata)
        for name, value in self.state_dict().items():
            if name not in compatible_state and "adapter" in name.split("."):
                compatible_state[name] = value.detach().clone()
        return super().load_state_dict(compatible_state, strict=strict, **kwargs)

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        



        cycle_curve_data = self.intra_flatten(cycle_curve_data)
        cycle_curve_data = self.intra_embed(cycle_curve_data)

        for i in range(self.e_layers):
            cycle_curve_data = self.intra_MLP[i](cycle_curve_data)

        cycle_curve_data = self.inter_flatten(cycle_curve_data)

        for i in range(self.d_layers):
            cycle_curve_data = self.inter_MLP[i](cycle_curve_data)

        preds = self.head_output(F.relu(cycle_curve_data))

        if return_embedding:
            return preds, cycle_curve_data
        else:
            return preds

    def save_adapter_weights(self, path):
        
        keep_state = {
            k: v for k, v in self.state_dict().items()
            if 'adapter' in k or 'head_output' in k
        }
        torch.save(keep_state, path)
        print(f"[Adapter] 权重已保存: {path}")

    def load_adapter_weights(self, path):
        
        state_dict = torch.load(path, map_location='cpu')
        self.load_state_dict(state_dict, strict=False)
        print(f"[Adapter] 权重已加载: {path}")
