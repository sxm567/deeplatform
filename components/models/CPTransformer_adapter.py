import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer
from utils.layers.SelfAttention_Family import FullAttention, AttentionLayer
from utils.layers.Embed import DataEmbedding, PositionalEmbedding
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
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.1, use_adapter=False, adapter_dim=8):
        super().__init__()
        
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.out_linear = nn.Linear(hidden_dim, in_dim)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(in_dim)

        self.use_adapter = use_adapter
        if self.use_adapter:
            self.adapter = Adapter(in_dim, adapter_dim, dropout)

    def forward(self, x):
        residual = x
        out = self.in_linear(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.out_linear(out)

        if self.use_adapter:
            out = out + self.adapter(out)

        out = self.dropout(out) + residual
        out = self.ln(out)
        return out



@R.model.register('CPTransformer_adapter')
class Model(nn.Module):
    def __init__(self, d_ff=256, d_model=128, charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0, e_layers=12, d_layers=6, factor=3, n_heads=4, activation='relu', output_num=1,
                 use_adapter=False,
                 adapter_dim=8,
                 freeze_base_model=True):
        super(Model, self).__init__()

        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers

        
        if use_adapter is None:
            use_adapter = False
        if adapter_dim is None:
            adapter_dim = 8
        self.use_adapter = use_adapter
        self.adapter_dim = adapter_dim

        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)

        
        self.intra_MLP = nn.ModuleList([
            MLPBlock(
                in_dim=self.d_model,
                hidden_dim=self.d_ff,
                out_dim=self.d_model,
                dropout=self.drop_rate,
                use_adapter=self.use_adapter,
                adapter_dim=self.adapter_dim
            ) for _ in range(e_layers)
        ])

        self.pe = PositionalEmbedding(self.d_model)

        
        self.inter_TransformerEncoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(True, factor, attention_dropout=dropout,
                                      output_attention=False), d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(d_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)
        self.inter_flatten = nn.Flatten(start_dim=1)
        self.projection = nn.Linear(d_model * self.early_cycle_threshold, output_num)

        

        
        self._print_trainable_stats()

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Load base checkpoints while retaining new PEFT initialization."""
        from collections import OrderedDict
        from copy import deepcopy

        current_state = self.state_dict()
        key_mapping = {}
        metadata_mapping = {}
        peft_keys = set()

        for module_name, module in self.named_modules():
            if isinstance(module, Adapter):
                prefix = f"{module_name}." if module_name else ""
                peft_keys.update(prefix + name for name, _ in module.named_parameters())


        compatible_state = OrderedDict()
        for name, value in state_dict.items():
            target_name = key_mapping.get(name, name)
            if target_name in compatible_state:
                raise RuntimeError(f"Duplicate checkpoint mapping: {target_name}")
            compatible_state[target_name] = value

        metadata = getattr(state_dict, "_metadata", None)
        if metadata is not None:
            compatible_state._metadata = deepcopy(metadata)
            for source_name, target_name in metadata_mapping.items():
                if source_name in metadata:
                    compatible_state._metadata.setdefault(target_name, deepcopy(metadata[source_name]))

        for name in peft_keys:
            if name in current_state and name not in compatible_state:
                compatible_state[name] = current_state[name]

        return super().load_state_dict(compatible_state, strict=strict, **kwargs)


    

    def _print_trainable_stats(self):

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())

        print(f"\n[PEFT统计] 可训练参数: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

        adapter_params = sum(p.numel() for n, p in self.named_parameters()
                             if 'adapter' in n.lower() and p.requires_grad)
        if adapter_params > 0:
            print(f"  - Adapter参数: {adapter_params:,}")

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):

        
        cycle_curve_data = self.intra_flatten(cycle_curve_data)
        cycle_curve_data = self.intra_embed(cycle_curve_data)

        for i in range(self.e_layers):
            cycle_curve_data = self.intra_MLP[i](cycle_curve_data)

        
        cycle_curve_data = self.pe(cycle_curve_data) + cycle_curve_data

        
        curve_attn_mask = curve_attn_mask.unsqueeze(1)
        curve_attn_mask = torch.repeat_interleave(curve_attn_mask, curve_attn_mask.shape[-1], dim=1)
        curve_attn_mask = curve_attn_mask.unsqueeze(1)
        curve_attn_mask = curve_attn_mask == 0

        
        output, attns = self.inter_TransformerEncoder(cycle_curve_data, attn_mask=curve_attn_mask)

        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        preds = self.projection(output)

        if return_embedding:
            return preds, output
        return preds

    
    def save_peft_weights(self, path):

        peft_state = {k: v for k, v in self.state_dict().items() if 'adapter' in k.lower()}
        torch.save(peft_state, path)
        print(f"[PEFT] 权重已保存: {path} (Adapter, {len(peft_state)} 个张量)")

    def load_peft_weights(self, path):

        state_dict = torch.load(path, map_location='cpu')
        self.load_state_dict(state_dict, strict=False)
        adapter_count = sum(1 for k in state_dict.keys() if 'adapter' in k.lower())
        print(f"[PEFT] 权重已加载: {path} (Adapter: {adapter_count})")