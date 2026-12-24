from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

ALL_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        rank: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.0,
        init_scale_b: float = 0.0,
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.active = True

        device = base.weight.device
        a = torch.empty(rank, base.in_features, device=device, dtype=torch.float32)
        if generator is not None:
            a.normal_(0.0, 1.0 / math.sqrt(base.in_features), generator=generator)
        else:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_A = nn.Parameter(a)

        b = torch.zeros(base.out_features, rank, device=device, dtype=torch.float32)
        if init_scale_b > 0.0:
            if generator is not None:
                b.normal_(0.0, init_scale_b / math.sqrt(rank), generator=generator)
            else:
                b.normal_(0.0, init_scale_b / math.sqrt(rank))
        self.lora_B = nn.Parameter(b)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active:
            return out
        x_drop = self.dropout(x)
        a = self.lora_A.to(dtype=x.dtype)
        b = self.lora_B.to(dtype=x.dtype)
        delta = F.linear(F.linear(x_drop, a), b) * self.scaling
        return out + delta

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.add_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
        return self.base


def _get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("Unsupported causal LM architecture: expected model.layers")


def attach_lora(
    model: nn.Module,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    target_modules: Iterable[str] = ALL_PROJECTIONS,
    layer_indices: list[int] | None = None,
    init_scale_b: float = 0.0,
    seed: int = 13,
) -> tuple[list[nn.Parameter], dict]:
    for p in model.parameters():
        p.requires_grad_(False)

    layers = _get_transformer_layers(model)
    num_layers = len(layers)
    if layer_indices is None:
        layer_indices = list(range(num_layers))
    else:
        layer_indices = sorted({i if i >= 0 else num_layers + i for i in layer_indices})

    targets = set(target_modules)
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)

    lora_params: list[nn.Parameter] = []
    attached_count = 0
    for idx in layer_indices:
        layer = layers[idx]
        for container_name in ("self_attn", "mlp"):
            container = getattr(layer, container_name, None)
            if container is None:
                continue
            for proj_name in ALL_PROJECTIONS:
                if proj_name not in targets or not hasattr(container, proj_name):
                    continue
                mod = getattr(container, proj_name)
                if isinstance(mod, nn.Linear):
                    wrapped = LoRALinear(
                        mod,
                        rank=rank,
                        alpha=alpha,
                        dropout=dropout,
                        init_scale_b=init_scale_b,
                        generator=gen,
                    )
                    setattr(container, proj_name, wrapped)
                    lora_params.extend([wrapped.lora_A, wrapped.lora_B])
                    attached_count += 1

    meta = {
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "target_modules": sorted(targets),
        "layer_indices": layer_indices,
        "num_layers": num_layers,
        "attached_modules": attached_count,
        "trainable_params": sum(p.numel() for p in lora_params),
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    return lora_params, meta


@contextmanager
def disable_lora(model: nn.Module):
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.active for m in mods]
    try:
        for m in mods:
            m.active = False
        yield
    finally:
        for m, state in zip(mods, prev):
            m.active = state


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            state[f"{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.float16)
            state[f"{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.float16)
    return state


def save_lora(model: nn.Module, meta: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model), out_dir / "adapter_weights.pt")
    (out_dir / "adapter_config.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def load_lora(model: nn.Module, adapter_dir: Path, merge: bool = False) -> dict:
    adapter_dir = Path(adapter_dir)
    meta = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    attach_lora(
        model,
        rank=meta["rank"],
        alpha=meta["alpha"],
        dropout=0.0,
        target_modules=meta["target_modules"],
        layer_indices=meta["layer_indices"],
        init_scale_b=0.0,
        seed=0,
    )
    state = torch.load(adapter_dir / "adapter_weights.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, LoRALinear):
                mod.lora_A.copy_(state[f"{name}.lora_A"].to(mod.lora_A.device, dtype=torch.float32))
                mod.lora_B.copy_(state[f"{name}.lora_B"].to(mod.lora_B.device, dtype=torch.float32))
    if merge:
        merge_lora(model)
    return meta


def merge_lora(model: nn.Module) -> None:
    layers = _get_transformer_layers(model)
    for layer in layers:
        for container_name in ("self_attn", "mlp"):
            container = getattr(layer, container_name, None)
            if container is None:
                continue
            for proj_name in ALL_PROJECTIONS:
                mod = getattr(container, proj_name, None)
                if isinstance(mod, LoRALinear):
                    setattr(container, proj_name, mod.merge_into_base())
