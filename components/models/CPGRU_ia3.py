import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer

from utils.layers.Embed import DataEmbedding
import numpy as np
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from core.register.registryhub import R



class Adapter(nn.Module):
    def __init__(self, d_model, adapter_dim=8, dropout=0.1):
        super().__init__()
        self.down_proj = nn.Linear(d_model, adapter_dim)
        self.up_proj = nn.Linear(adapter_dim, d_model)
        self.activation = F.relu
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.down_proj(x)
        h = self.activation(h)
        h = self.dropout(h)
        h = self.up_proj(h)
        return h



class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate,
                 use_adapter=False, adapter_dim=8,
                 use_ia3=False):
        super(MLPBlock, self).__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

        
        self.use_adapter = use_adapter
        if self.use_adapter:
            self.adapter = Adapter(out_dim, adapter_dim, drop_rate)

        
        self.use_ia3 = use_ia3
        if self.use_ia3:
            
            self.ia3_scale = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, x):
        


        out = self.in_linear(x)
        out = F.relu(out)

        
        if self.use_ia3:
            out = out * self.ia3_scale

        out = self.dropout(out)
        out = self.out_linear(out)

        if self.use_adapter:
            out = out + self.adapter(out)

        out = self.ln(self.dropout(out) + x)
        return out



@R.model.register('CPGRU_ia3')
class Model(nn.Module):
    def __init__(self, d_ff=256, d_model=128, charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0.05, e_layers=6, lstm_layers=4, output_num=1,
                 use_adapter=None, adapter_dim=None,
                 use_ia3=None,
                 freeze_base_model=True):
        super(Model, self).__init__()
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.d_model = d_model
        self.d_ff = d_ff
        self.e_layers = e_layers

        
        if use_adapter is None:
            use_adapter = False
        if adapter_dim is None:
            adapter_dim = 8
        if use_ia3 is None:
            use_ia3 = False
        self.use_adapter = use_adapter
        self.adapter_dim = adapter_dim
        self.use_ia3 = use_ia3

        
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)

        
        self.intra_MLP = nn.ModuleList([
            MLPBlock(
                in_dim=self.d_model,
                hidden_dim=self.d_ff,
                out_dim=self.d_model,
                drop_rate=self.drop_rate,
                use_adapter=self.use_adapter,
                adapter_dim=self.adapter_dim,
                use_ia3=self.use_ia3,
            ) for _ in range(e_layers)
        ])

        
        self.inter_cycle_GRU = nn.GRU(
            d_model, d_ff, lstm_layers,
            batch_first=True, dropout=self.drop_rate, bidirectional=False
        )

        
        if self.use_adapter:
            self.gru_adapter = Adapter(d_ff, self.adapter_dim, self.drop_rate)

        
        if self.use_ia3:
            self.ia3_scale_v = nn.Parameter(torch.ones(d_ff))

        self.projection = nn.Linear(d_ff, output_num)
    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Load base weights, retaining only missing Adapter/IA3 values."""
        from collections import OrderedDict
        from copy import deepcopy

        compatible_state = OrderedDict(state_dict)
        metadata = getattr(state_dict, "_metadata", None)
        if metadata is not None:
            compatible_state._metadata = deepcopy(metadata)

        current_state = self.state_dict()
        peft_keys = set()
        for module_name, module in self.named_modules():
            if isinstance(module, Adapter):
                prefix = f"{module_name}." if module_name else ""
                peft_keys.update(prefix + name for name in module.state_dict())
        peft_keys.update(
            name for name in current_state
            if name.rsplit(".", 1)[-1].startswith("ia3_scale")
        )
        for name in current_state:
            if name in peft_keys and name not in compatible_state:
                compatible_state[name] = current_state[name].detach().clone()

        return super().load_state_dict(compatible_state, strict=strict, **kwargs)


    def _print_trainable_stats(self):
        
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())

        print(f"\n[PEFT统计] 可训练参数: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

        adapter_params = sum(p.numel() for n, p in self.named_parameters()
                             if 'adapter' in n.lower() and p.requires_grad)
        ia3_params = sum(p.numel() for n, p in self.named_parameters()
                         if 'ia3_scale' in n.lower() and p.requires_grad)
        if adapter_params > 0:
            print(f"  - Adapter参数: {adapter_params:,}")
        if ia3_params > 0:
            print(f"  - (IA)³参数: {ia3_params:,}")

    def classification(self, x_enc, curve_attn_mask, return_embedding=False):
        
        x_enc = self.intra_flatten(x_enc)
        x_enc = self.intra_embed(x_enc)
        for i in range(self.e_layers):
            x_enc = self.intra_MLP[i](x_enc)

        
        lengths = torch.sum(curve_attn_mask, dim=1).cpu()
        x_enc = pack_padded_sequence(x_enc, lengths=lengths, batch_first=True, enforce_sorted=False)
        x_enc, _ = self.inter_cycle_GRU(x_enc)
        x_enc, lens_unpacked = pad_packed_sequence(x_enc, True)
        idx = (torch.as_tensor(lengths, device=x_enc.device, dtype=torch.long) - 1).view(-1, 1).expand(
            len(lengths), x_enc.size(2))
        idx = idx.unsqueeze(1)
        x_enc = x_enc.gather(1, idx).squeeze(1)

        
        if self.use_adapter:
            x_enc = x_enc + self.gru_adapter(x_enc)

        
        if self.use_ia3:
            x_enc = x_enc * self.ia3_scale_v

        output = self.projection(x_enc)
        if return_embedding:
            return output, x_enc
        return output

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        




        if return_embedding:
            dec_out, embedding = self.classification(cycle_curve_data, curve_attn_mask,
                                                     return_embedding=return_embedding)
            return dec_out, embedding
        else:
            dec_out = self.classification(cycle_curve_data, curve_attn_mask,
                                          return_embedding=return_embedding)
            return dec_out

    
    def save_peft_weights(self, path):
        
        peft_state = {k: v for k, v in self.state_dict().items()
                      if 'adapter' in k.lower() or 'ia3_scale' in k.lower()}
        torch.save(peft_state, path)
        adapter_count = sum(1 for k in peft_state.keys() if 'adapter' in k.lower())
        ia3_count = sum(1 for k in peft_state.keys() if 'ia3_scale' in k.lower())
        print(f"[PEFT] 权重已保存: {path} (Adapter: {adapter_count}, IA3: {ia3_count})")

    def load_peft_weights(self, path):
        
        state_dict = torch.load(path, map_location='cpu')
        self.load_state_dict(state_dict, strict=False)
        adapter_count = sum(1 for k in state_dict.keys() if 'adapter' in k.lower())
        ia3_count = sum(1 for k in state_dict.keys() if 'ia3_scale' in k.lower())
        print(f"[PEFT] 权重已加载: {path} (Adapter: {adapter_count}, IA3: {ia3_count})")