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



class LoRALayer(nn.Module):
    def __init__(self, in_features, out_features, rank=4, lora_alpha=1):
        super().__init__()
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / rank

        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x):
        return (x @ self.lora_A @ self.lora_B) * self.scaling


class LinearWithLoRA(nn.Module):
    def __init__(self, original_linear, rank=4, lora_alpha=1):
        super().__init__()
        self.original = original_linear
        self.lora = LoRALayer(original_linear.in_features,
                              original_linear.out_features,
                              rank, lora_alpha)
        

    def forward(self, x):
        return self.original(x) + self.lora(x)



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



@R.model.register('CPTransformer_adapter_lora')
class Model(nn.Module):
    def __init__(self, d_ff=256, d_model=128, charge_discharge_length=300, early_cycle_threshold=100,
                 dropout=0, e_layers=12, d_layers=6, factor=3, n_heads=4, activation='relu', output_num=1,
                 use_adapter=False, adapter_dim=8,
                 enable_lora=False,
                 lora_rank=4,
                 lora_alpha=1,
                 lora_target_modules=None,
                 freeze_base_model=True):
        super(Model, self).__init__()

        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers
        self.enable_lora = enable_lora

        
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

        

        
        if enable_lora:
            target_modules = lora_target_modules or ["query_projection", "value_projection", "key_projection"]
            self._inject_lora(lora_rank, lora_alpha, target_modules)

        

        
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
            prefix = f"{module_name}." if module_name else ""
            if isinstance(module, LinearWithLoRA):
                for name in module.original.state_dict():
                    key_mapping[prefix + name] = prefix + "original." + name
                metadata_mapping[module_name] = module_name + ".original"
            if isinstance(module, (Adapter, LoRALayer)):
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



    def _inject_lora(self, rank, alpha, target_modules):

        if isinstance(target_modules, str):
            target_modules = [m.strip() for m in target_modules.split(',')]

        
        name_mapping = {
            'q_proj': 'query_projection',
            'k_proj': 'key_projection',
            'v_proj': 'value_projection',
            'o_proj': 'out_projection'
        }

        actual_targets = []
        for name in target_modules:
            if name in name_mapping:
                actual_targets.append(name_mapping[name])
            elif name in name_mapping.values():
                actual_targets.append(name)
            else:
                print(f"[LoRA警告] 未知模块名: {name}，跳过")

        print(f"[LoRA] 目标模块: {actual_targets}")

        injected_count = 0
        for name, module in self.named_modules():
            if 'attention' in name.lower() and 'inner_attention' not in name.lower() and 'dropout' not in name.lower():
                for proj_name in actual_targets:
                    if hasattr(module, proj_name):
                        original_layer = getattr(module, proj_name)
                        if isinstance(original_layer, nn.Linear) and not isinstance(original_layer, LinearWithLoRA):
                            lora_layer = LinearWithLoRA(original_layer, rank, alpha)
                            setattr(module, proj_name, lora_layer)
                            injected_count += 1
                            print(f"[LoRA] ✓ 注入: {name}.{proj_name}")

        print(f"[LoRA] 总计注入: {injected_count} 个投影层")
        return injected_count

    

    def _print_trainable_stats(self):

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())

        print(f"\n[PEFT统计] 可训练参数: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

        
        lora_params = sum(p.numel() for n, p in self.named_parameters() if 'lora_' in n and p.requires_grad)
        adapter_params = sum(p.numel() for n, p in self.named_parameters() if 'adapter' in n and p.requires_grad)

        if lora_params > 0:
            print(f"  - LoRA参数: {lora_params:,}")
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

        peft_state = {k: v for k, v in self.state_dict().items()
                      if 'lora_' in k or 'adapter' in k}
        torch.save(peft_state, path)
        print(f"[PEFT] 权重已保存: {path} (LoRA+Adapter, {len(peft_state)} 个张量)")

    def load_peft_weights(self, path):

        state_dict = torch.load(path, map_location='cpu')
        self.load_state_dict(state_dict, strict=False)

        lora_count = sum(1 for k in state_dict.keys() if 'lora_' in k)
        adapter_count = sum(1 for k in state_dict.keys() if 'adapter' in k)
        print(f"[PEFT] 权重已加载: {path} (LoRA: {lora_count}, Adapter: {adapter_count})")

    def save_lora_weights(self, path):

        lora_state = {k: v for k, v in self.state_dict().items() if 'lora_' in k}
        torch.save(lora_state, path)
        print(f"[LoRA] 权重已保存: {path}")

    def load_lora_weights(self, path):

        state_dict = torch.load(path, map_location='cpu')
        self.load_state_dict(state_dict, strict=False)
        print(f"[LoRA] 权重已加载: {path}")
