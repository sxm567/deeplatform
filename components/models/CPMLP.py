import torch.nn as nn
import torch.nn.functional as F
from core.register.registryhub import R


class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate):
        super(MLPBlock, self).__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):
        '''
        x: [B, *, in_dim]
        '''
        out = self.in_linear(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.out_linear(out)
        out = self.ln(self.dropout(out) + x)
        return out

@R.model.register('CPMLP')
class Model(nn.Module):
    def __init__(self, d_ff=256, d_model=128,
                 charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0, e_layers=4, d_layers=2):
        super(Model, self).__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers
        self.d_layers = d_layers
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        self.intra_MLP = nn.ModuleList(
            [MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(self.e_layers)])
        self.inter_flatten = nn.Sequential(nn.Flatten(start_dim=1),
                                           nn.Linear(self.early_cycle_threshold * self.d_model, self.d_model))
        self.inter_MLP = nn.ModuleList(
            [MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(self.d_layers)])
        self.head_output = nn.Linear(self.d_model, 1)

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False, knowldege = False):
        '''
        cycle_curve_data: [B, early_cycle, fixed_len, num_var]
        curve_attn_mask: [B, early_cycle]
        '''
        # tmp_curve_attn_mask = curve_attn_mask.unsqueeze(-1).unsqueeze(-1) * torch.ones_like(cycle_curve_data)
        # cycle_curve_data[tmp_curve_attn_mask==0] = 0 # set the unseen data as zeros
        hidden_features = []
        cycle_curve_data = self.intra_flatten(cycle_curve_data)  # [B, early_cycle, fixed_len * num_var]
        cycle_curve_data = self.intra_embed(cycle_curve_data)
        for i in range(self.e_layers):
            cycle_curve_data = self.intra_MLP[i](cycle_curve_data)  # [B, early_cycle, d_model]

        cycle_curve_data = self.inter_flatten(cycle_curve_data)  # [B, d_model]
        for i in range(self.d_layers):
            cycle_curve_data = self.inter_MLP[i](cycle_curve_data)  # [B, d_model]
            hidden_features.append(cycle_curve_data)

        preds = self.head_output(F.relu(cycle_curve_data))
        if return_embedding:
            return preds, cycle_curve_data
        if knowldege:
            return preds, hidden_features
        else:
            return preds
