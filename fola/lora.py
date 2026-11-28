# Modified from BAGEL (ByteDance-Seed, Apache-2.0); original copyright and license notices are retained.
"""Lightweight LoRA (Low-Rank Adaptation) for selective module adaptation in MoT.

``LoRALinear`` retains the base ``nn.Linear`` weight and bias under their original
state-dict key names and adds ``lora_A`` and ``lora_B`` parameters.
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fola.modeling.bagel.qwen2_navit import Qwen2MoTDecoderLayer


class LoRALinear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` with low-rank adaptation.

    ``forward(x) = F.linear(x, weight, bias) + (dropout(x) @ A^T @ B^T) * scaling``
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 32,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.scaling = alpha / rank

        self.weight = base_layer.weight
        self.weight.requires_grad = False
        if base_layer.bias is not None:
            self.bias = base_layer.bias
            self.bias.requires_grad = False
        else:
            self.register_parameter("bias", None)

        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = (self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Linear:
        """Fold LoRA into the base weight and return a plain ``nn.Linear``."""
        merged = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None)
        merged.weight.data = self.weight.data + (
            (self.lora_B @ self.lora_A).to(self.weight.dtype) * self.scaling
        )
        if self.bias is not None:
            merged.bias.data = self.bias.data
        return merged


GEN_ATTN_MODULES: Tuple[str, ...] = ("q_proj_moe_gen", "v_proj_moe_gen")
GEN_MLP_MODULES: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")


def apply_gen_lora(
    model: nn.Module,
    rank: int = 32,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> Dict[str, LoRALinear]:
    """Attach LoRA adapters to the generation expert projections in-place."""
    if rank <= 0:
        raise ValueError("LoRA rank must be a positive integer.")

    layers = model.language_model.model.layers
    applied: Dict[str, LoRALinear] = {}
    for idx, layer in enumerate(layers):
        if not isinstance(layer, Qwen2MoTDecoderLayer):
            continue
        for attr in GEN_ATTN_MODULES:
            old = getattr(layer.self_attn, attr)
            new = LoRALinear(old, rank, alpha, dropout)
            setattr(layer.self_attn, attr, new)
            applied[f"layers.{idx}.self_attn.{attr}"] = new

        gen_mlp = layer.mlp_moe_gen
        for attr in GEN_MLP_MODULES:
            old = getattr(gen_mlp, attr)
            new = LoRALinear(old, rank, alpha, dropout)
            setattr(gen_mlp, attr, new)
            applied[f"layers.{idx}.mlp_moe_gen.{attr}"] = new

    return applied


def merge_lora_into_model(model: nn.Module) -> None:
    """Fold all LoRA adapters into their base weights in-place."""
    for module in model.modules():
        for attr_name in list(vars(module)):
            child = getattr(module, attr_name, None)
            if isinstance(child, LoRALinear):
                setattr(module, attr_name, child.merge_and_unload())
