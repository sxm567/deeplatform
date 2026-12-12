import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer
from utils.layers.SelfAttention_Family import FullAttention, AttentionLayer
from utils.layers.Embed import DataEmbedding, PositionalEmbedding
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


@R.model.register('CPTransformer_bitfit')
class Model(nn.Module):
    def __init__(self, d_ff=256, d_model=128, charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0, e_layers=12, d_layers=6, factor=3, n_heads=4, activation='relu', output_num=1):
        super(Model, self).__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers
        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        self.intra_MLP = nn.ModuleList(
            [MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(e_layers)])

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

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """BitFit adds no new tensors, so all checkpoint keys remain strict."""
        from collections import OrderedDict
        from copy import deepcopy

        compatible_state = OrderedDict(state_dict)
        metadata = getattr(state_dict, "_metadata", None)
        if metadata is not None:
            compatible_state._metadata = deepcopy(metadata)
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


    def get_trainable_params(self):



        return [p for p in self.parameters() if p.requires_grad]

    def print_trainable_status(self):



        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[BitFit 状态] 可训练: {trainable:,} / {total:,} ({100 * trainable / total:.4f}%)")
        return trainable, total