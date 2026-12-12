from collections import OrderedDict
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from core.register.registryhub import R


class IA3Adapter(nn.Module):
    








    def __init__(self, dim, init_scale=1.0):
        super(IA3Adapter, self).__init__()
        
        self.ia3_scale = nn.Parameter(torch.ones(dim) * init_scale)
        self.dim = dim

    def forward(self, x):
        



        return x * self.ia3_scale

    def merge_weights(self, linear_weight):
        



        if linear_weight.dim() == 2 and linear_weight.size(1) == self.dim:
            return linear_weight * self.ia3_scale.unsqueeze(0)
        return linear_weight


class MLPBlock_IA3(nn.Module):
    





    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate, use_ia3=True, ia3_init_scale=1.0):
        super(MLPBlock_IA3, self).__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

        self.use_ia3 = use_ia3
        if use_ia3:
            self.ia3_hidden = IA3Adapter(hidden_dim, init_scale=ia3_init_scale)
            self.ia3_out = IA3Adapter(out_dim, init_scale=ia3_init_scale)


    def forward(self, x):
        
        out = self.in_linear(x)

        if self.use_ia3:
            out = self.ia3_hidden(out)

        out = F.relu(out)
        out = self.dropout(out)

        out = self.out_linear(out)

        if self.use_ia3:
            out = self.ia3_out(out)

        out = self.ln(self.dropout(out) + x)
        return out



    def get_ia3_parameters(self):
        
        if self.use_ia3:
            return list(self.ia3_hidden.parameters()) + list(self.ia3_out.parameters())
        return []


@R.model.register('CPMLP_IA3')
class Model_IA3(nn.Module):
    










    def __init__(self, d_ff=256, d_model=128, charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0, e_layers=4, d_layers=2,
                 use_ia3=True, ia3_layers='all', ia3_init_scale=1.0):
        







        super(Model_IA3, self).__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers
        self.d_layers = d_layers
        self.use_ia3 = use_ia3
        self.ia3_layers = ia3_layers

        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)

        use_ia3_intra = use_ia3 and (ia3_layers in ['all', 'intra_only'])
        self.intra_MLP = nn.ModuleList([
            MLPBlock_IA3(self.d_model, self.d_ff, self.d_model, self.drop_rate,
                         use_ia3=use_ia3_intra, ia3_init_scale=ia3_init_scale)
            for _ in range(e_layers)
        ])

        self.inter_flatten = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(self.early_cycle_threshold * self.d_model, self.d_model)
        )

        use_ia3_inter = use_ia3 and (ia3_layers in ['all', 'inter_only'])
        self.inter_MLP = nn.ModuleList([
            MLPBlock_IA3(self.d_model, self.d_ff, self.d_model, self.drop_rate,
                         use_ia3=use_ia3_inter, ia3_init_scale=ia3_init_scale)
            for _ in range(d_layers)
        ])

        self.head_output = nn.Linear(self.d_model, 1)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        compatible_state = OrderedDict(state_dict)
        if hasattr(state_dict, "_metadata"):
            compatible_state._metadata = deepcopy(state_dict._metadata)
        for name, value in self.state_dict().items():
            if name not in compatible_state and name.endswith(".ia3_scale"):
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




    def get_ia3_parameters(self):
        
        ia3_params = []
        for mlp_block in self.intra_MLP:
            ia3_params.extend(mlp_block.get_ia3_parameters())
        for mlp_block in self.inter_MLP:
            ia3_params.extend(mlp_block.get_ia3_parameters())
        return ia3_params

    def count_parameters(self, verbose=True):
        
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        ia3_params = sum(p.numel() for p in self.get_ia3_parameters())
        intra_ia3 = sum(sum(p.numel() for p in m.get_ia3_parameters()) for m in self.intra_MLP)
        inter_ia3 = sum(sum(p.numel() for p in m.get_ia3_parameters()) for m in self.inter_MLP)

        stats = {
            'total_params': total,
            'trainable_params': trainable,
            'ia3_params': ia3_params,
            'frozen_params': total - trainable,
            'intra_ia3_params': intra_ia3,
            'inter_ia3_params': inter_ia3,
            'trainable_ratio': trainable / total * 100
        }

        if verbose:
            print("\n" + "=" * 50)
            print("CPMLP with IA3 Parameter Statistics")
            print("=" * 50)
            print(f"Total Parameters:     {total:,}")
            print(f"Trainable Parameters: {trainable:,} ({stats['trainable_ratio']:.4f}%)")
            print(f"IA3 Parameters:       {ia3_params:,}")
            print(f"  - Intra IA3:        {intra_ia3:,}")
            print(f"  - Inter IA3:        {inter_ia3:,}")
            print(f"Frozen Parameters:    {total - trainable:,}")
            print("=" * 50 + "\n")

        return stats



Model = Model_IA3
MLPBlock = MLPBlock_IA3
