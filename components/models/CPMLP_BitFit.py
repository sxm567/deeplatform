from collections import OrderedDict
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.layers.Autoformer_EncDec import series_decomp
from core.register.registryhub import R

class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate):
        super(MLPBlock, self).__init__()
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


@R.model.register('CPMLP_BitFit')
class Model(nn.Module):
    def __init__(self, d_ff=256, d_model=128, charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0, e_layers=4, d_layers=2, bitfit_mode=False):
        super(Model, self).__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers
        self.d_layers = d_layers

        self.bitfit_mode = bitfit_mode

        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length*3, self.d_model)
        self.intra_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(e_layers)])

        self.inter_flatten = nn.Sequential(nn.Flatten(start_dim=1), nn.Linear(self.early_cycle_threshold*self.d_model, self.d_model))
        self.inter_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(d_layers)])
        self.head_output = nn.Linear(self.d_model, 1)


    def get_trainable_params(self):
        


        return [p for p in self.parameters() if p.requires_grad]

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        compatible_state = OrderedDict(state_dict)
        if hasattr(state_dict, "_metadata"):
            compatible_state._metadata = deepcopy(state_dict._metadata)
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
