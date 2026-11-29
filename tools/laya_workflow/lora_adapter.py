"""Adaptador LoRA/DoRA leve em PyTorch puro com merge exato e Model Soup."""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Camada Linear com adaptacao de baixo rank W + (alpha/r) * B @ A."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank LoRA deve ser >= 1")
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        for param in self.base.parameters():
            param.requires_grad = False
        dev, dtype = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(self.rank, base.in_features, device=dev, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.rank, device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Soma saida congelada com delta de baixo rank."""
        base_out = self.base(x)
        delta = (self.drop(x) @ self.lora_a.t()) @ self.lora_b.t()
        return base_out + delta * self.scaling

    def merged_weight(self) -> torch.Tensor:
        """Retorna matriz de pesos fundida W + scaling * (B @ A)."""
        return self.base.weight.detach() + self.scaling * (self.lora_b.detach() @ self.lora_a.detach())


def inject_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.10,
    target_substrings: tuple[str, ...] = ("q_proj", "v_proj", "o_proj", "Wqkv"),
    last_n_layers: int = 4,
) -> int:
    """Injeta LoRALinear nas camadas alvo (filtrando ultimas N camadas quando aplicavel)."""
    candidates: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(sub in full_name for sub in target_substrings):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        candidates.append((parent, attr, module))
    if last_n_layers > 0 and len(candidates) > last_n_layers * len(target_substrings):
        candidates = candidates[-(last_n_layers * len(target_substrings)) :]
    for parent, attr, linear in candidates:
        setattr(parent, attr, LoRALinear(linear, rank=rank, alpha=alpha, dropout=dropout))
    return len(candidates)


def merge_and_unload(model: nn.Module) -> int:
    """Funde os deltas B@A nos pesos base e restaura nn.Linear padrao."""
    merged = 0
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        new_linear = nn.Linear(
            module.base.in_features,
            module.base.out_features,
            bias=module.base.bias is not None,
            device=module.base.weight.device,
            dtype=module.base.weight.dtype,
        )
        with torch.no_grad():
            new_linear.weight.copy_(module.merged_weight())
            if module.base.bias is not None and new_linear.bias is not None:
                new_linear.bias.copy_(module.base.bias.detach())
        setattr(parent, attr, new_linear)
        merged += 1
    return merged


def build_model_soup(base_state: dict[str, torch.Tensor], merged_states: list[dict[str, torch.Tensor]]) -> dict:
    """Calcula Model Soup somando a media dos deltas ja fundidos (W_i - W_base)."""
    if not merged_states:
        raise ValueError("Model Soup exige ao menos um checkpoint fundido")
    k = float(len(merged_states))
    soup: dict[str, torch.Tensor] = {}
    for key, base_w in base_state.items():
        if not torch.is_floating_point(base_w):
            soup[key] = base_w.clone()
            continue
        acc = torch.zeros_like(base_w, dtype=torch.float32)
        for st in merged_states:
            acc += st[key].detach().to(torch.float32) - base_w.detach().to(torch.float32)
        soup[key] = (base_w.detach().to(torch.float32) + acc / k).to(base_w.dtype)
    return soup
