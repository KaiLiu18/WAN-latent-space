from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: float = 8.0
    dropout: float = 0.0
    target_suffixes: tuple[str, ...] = (
        ".q",
        ".k",
        ".v",
        ".o",
        ".ffn.0",
        ".ffn.2",
    )


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.lora_a.to(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_b.to(device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)
        for param in self.base.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


def _matches(name: str, suffixes: tuple[str, ...]) -> bool:
    return any(name == suffix.lstrip(".") or name.endswith(suffix) for suffix in suffixes)


def inject_lora(model: nn.Module, config: LoRAConfig) -> list[str]:
    replaced = []
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{module_name}.{child_name}" if module_name else child_name
            if isinstance(child, nn.Linear) and _matches(full_name, config.target_suffixes):
                setattr(
                    module,
                    child_name,
                    LoRALinear(child, config.rank, config.alpha, config.dropout),
                )
                replaced.append(full_name)
    return replaced


def mark_only_lora_as_trainable(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_("lora_a" in name or "lora_b" in name)


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in model.state_dict().items()
        if "lora_a" in name
        or "lora_b" in name
        or name.startswith("patch_embedding.")
        or name.startswith("head.")
    }
