import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer
from utils.layers.SelfAttention_Family import FullAttention, AttentionLayer
from utils.layers.Embed import DataEmbedding, PositionalEmbedding
from core.register.registryhub import R


class IA3FFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1, activation="relu", use_ia3=False):
        super().__init__()
        self.use_ia3 = use_ia3
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

        
        if use_ia3:
            self.ia3_scale = nn.Parameter(torch.ones(d_ff))

    def forward(self, x):
        out = self.linear1(x)
        out = self.activation(out)
        out = self.dropout1(out)

        
        if self.use_ia3:
            out = out * self.ia3_scale.unsqueeze(0).unsqueeze(0)

        out = self.linear2(out)
        out = self.dropout2(out)
        return out



class IA3EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout=0.1, activation="relu", use_ia3=False):
        super().__init__()
        self.use_ia3 = use_ia3
        
        self.attention = attention
        
        self.ffn = IA3FFN(d_model, d_ff, dropout, activation, use_ia3=use_ia3)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        
        attn_out, attn = self.attention(x, x, x, attn_mask=attn_mask, tau=tau, delta=delta)
        x = x + self.dropout1(attn_out)
        x = self.norm1(x)

        
        ffn_out = self.ffn(x)
        x = x + self.dropout2(ffn_out)
        x = self.norm2(x)
        return x, attn
class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate, use_ia3=False, ia3_dim=None):
        super(MLPBlock, self).__init__()
        self.use_ia3 = use_ia3
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

        if use_ia3:
            self.ia3_scale = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, x):
        out = self.in_linear(x)
        out = F.relu(out)
        out = self.dropout(out)

        if self.use_ia3:
            out = out * self.ia3_scale.unsqueeze(0).unsqueeze(0)

        out = self.out_linear(out)
        out = self.ln(self.dropout(out) + x)
        return out


class IA3AttentionLayer(nn.Module):


    def __init__(self, attention, d_model, n_heads, use_ia3=False):
        super().__init__()
        self.attention = attention
        self.use_ia3 = use_ia3

        
        d_keys = d_model // n_heads
        d_values = d_model // n_heads

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

        
        if use_ia3:
            self.ia3_scale_k = nn.Parameter(torch.ones(d_keys))
            self.ia3_scale_v = nn.Parameter(torch.ones(d_values))

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        
        Q = self.query_projection(queries).view(B, L, H, -1)
        K = self.key_projection(keys).view(B, S, H, -1)
        V = self.value_projection(values).view(B, S, H, -1)

        
        if self.use_ia3:
            K = K * self.ia3_scale_k.view(1, 1, 1, -1)
            V = V * self.ia3_scale_v.view(1, 1, 1, -1)

        
        out, attn = self.attention(Q, K, V, attn_mask, tau=tau, delta=delta)

        
        out = out.view(B, L, -1)
        return self.out_projection(out), attn


@R.model.register('CPTransformer_ia3')
class Model(nn.Module):
    def __init__(self, d_ff=256, d_model=128, charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0, e_layers=12, d_layers=6, factor=3, n_heads=4, activation='relu', output_num=1,
                 use_ia3=False):
        super(Model, self).__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)

        self.use_ia3 = use_ia3

        
        self.intra_MLP = nn.ModuleList([
            MLPBlock(
                self.d_model,
                self.d_ff,
                self.d_model,
                self.drop_rate,
                use_ia3=self.use_ia3,
                ia3_dim=self.d_ff if self.use_ia3 else None
            ) for _ in range(e_layers)
        ])

        self.pe = PositionalEmbedding(self.d_model)

        
        if self.use_ia3:
            self.inter_TransformerEncoder = Encoder(
                [
                    IA3EncoderLayer(
                        IA3AttentionLayer(
                            FullAttention(True, factor,
                                          attention_dropout=dropout,
                                          output_attention=False),
                            d_model,
                            n_heads,
                            use_ia3=True
                        ),
                        d_model,
                        d_ff,
                        dropout=dropout,
                        activation=activation,
                        use_ia3=True
                    ) for l in range(d_layers)
                ]
            )
        else:
            self.inter_TransformerEncoder = Encoder(
                [
                    EncoderLayer(
                        AttentionLayer(
                            FullAttention(True, factor,
                                          attention_dropout=dropout,
                                          output_attention=False),
                            d_model, n_heads
                        ),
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

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Load base Transformer weights into IA3 modules without skipping base keys."""
        from collections import OrderedDict
        from copy import deepcopy

        current_state = self.state_dict()
        key_mapping = {}
        metadata_mapping = {}
        for module_name, module in self.named_modules():
            if isinstance(module, IA3EncoderLayer):
                prefix = module_name + "."
                for source_layer, target_layer in (("conv1", "ffn.linear1"),
                                                   ("conv2", "ffn.linear2")):
                    metadata_mapping[prefix + source_layer] = prefix + target_layer
                    for suffix in ("weight", "bias"):
                        target_name = prefix + target_layer + "." + suffix
                        if target_name in current_state:
                            key_mapping[prefix + source_layer + "." + suffix] = target_name

        peft_keys = {name for name, _ in self.named_parameters()
                     if name.rsplit(".", 1)[-1] in
                     ("ia3_scale", "ia3_scale_k", "ia3_scale_v")}
        compatible_state = OrderedDict()
        for name, value in state_dict.items():
            target_name = key_mapping.get(name, name)
            if target_name in compatible_state:
                raise RuntimeError(f"Duplicate checkpoint mapping: {target_name}")
            if name in key_mapping and name.endswith(".weight"):
                if value.ndim == 3 and value.shape[-1] == 1:
                    value = value.squeeze(-1)
            compatible_state[target_name] = value

        metadata = getattr(state_dict, "_metadata", None)
        if metadata is not None:
            compatible_state._metadata = deepcopy(metadata)
            for source_name, target_name in metadata_mapping.items():
                if source_name in metadata:
                    compatible_state._metadata.setdefault(target_name, deepcopy(metadata[source_name]))

        for name in peft_keys:
            if name not in compatible_state:
                compatible_state[name] = current_state[name]

        return super().load_state_dict(compatible_state, strict=strict, **kwargs)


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