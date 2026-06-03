from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from wan.modules.model import WanModel


def compute_seq_len(
    feature_shape: tuple[int, int, int, int],
    patch_size: tuple[int, int, int] = (1, 2, 2),
    sp_size: int = 1,
) -> int:
    _, frames, height, width = feature_shape
    pt, ph, pw = patch_size
    if frames % pt or height % ph or width % pw:
        raise ValueError(
            f"feature shape {feature_shape} must be divisible by patch_size {patch_size}"
        )
    seq_len = (frames // pt) * (height // ph) * (width // pw)
    if sp_size > 1:
        seq_len = ((seq_len + sp_size - 1) // sp_size) * sp_size
    return seq_len


def _init_patch_embedding(new: nn.Conv3d, old: nn.Conv3d) -> None:
    nn.init.xavier_uniform_(new.weight.flatten(1))
    if new.bias is not None:
        nn.init.zeros_(new.bias)
    shared = min(new.weight.shape[1], old.weight.shape[1])
    with torch.no_grad():
        new.weight[:, :shared].copy_(old.weight[:, :shared])
        if new.bias is not None and old.bias is not None:
            new.bias.copy_(old.bias)


def adapt_wan_model_channels(
    model: "WanModel",
    feature_channels: int,
    out_channels: int | None = None,
) -> "WanModel":
    from wan.modules.model import Head

    out_channels = out_channels or feature_channels
    old_patch = model.patch_embedding
    if old_patch.in_channels != feature_channels:
        new_patch = nn.Conv3d(
            feature_channels,
            old_patch.out_channels,
            kernel_size=old_patch.kernel_size,
            stride=old_patch.stride,
            padding=old_patch.padding,
            dilation=old_patch.dilation,
            bias=old_patch.bias is not None,
        )
        _init_patch_embedding(new_patch, old_patch)
        model.patch_embedding = new_patch.to(
            device=old_patch.weight.device, dtype=old_patch.weight.dtype
        )

    if model.out_dim != out_channels:
        model.head = Head(model.dim, out_channels, model.patch_size, model.eps).to(
            device=old_patch.weight.device, dtype=old_patch.weight.dtype
        )

    model.in_dim = feature_channels
    model.out_dim = out_channels
    if hasattr(model, "register_to_config"):
        model.register_to_config(in_dim=feature_channels, out_dim=out_channels)
    return model


def _cfg_value(config, name: str, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _safetensors_files(checkpoint_dir: str | Path) -> list[Path]:
    return sorted(Path(checkpoint_dir).glob("*.safetensors"))


def _infer_safetensors_io_dims(
    checkpoint_dir: str | Path,
    patch_size: tuple[int, int, int],
) -> tuple[int, int]:
    from safetensors import safe_open

    in_dim = None
    out_dim = None
    patch_volume = math.prod(patch_size)
    for path in _safetensors_files(checkpoint_dir):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if in_dim is None and "patch_embedding.weight" in keys:
                in_dim = int(handle.get_tensor("patch_embedding.weight").shape[1])
            if out_dim is None and "head.head.weight" in keys:
                out_dim = int(handle.get_tensor("head.head.weight").shape[0] // patch_volume)
        if in_dim is not None and out_dim is not None:
            break
    return in_dim or 16, out_dim or 16


def _load_safetensors_state_dict(checkpoint_dir: str | Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    state = {}
    files = _safetensors_files(checkpoint_dir)
    if not files:
        raise FileNotFoundError(f"no safetensors shards found in {checkpoint_dir}")
    for path in files:
        state.update(load_file(str(path), device="cpu"))
    return state


def _build_wan_model_from_config(
    config,
    in_dim: int,
    out_dim: int,
    model_type: str = "ti2v",
) -> "WanModel":
    from wan.modules.model import WanModel

    return WanModel(
        model_type=_cfg_value(config, "model_type", model_type),
        patch_size=tuple(_cfg_value(config, "patch_size", (1, 2, 2))),
        text_len=int(_cfg_value(config, "text_len", 512)),
        in_dim=in_dim,
        dim=int(_cfg_value(config, "dim")),
        ffn_dim=int(_cfg_value(config, "ffn_dim")),
        freq_dim=int(_cfg_value(config, "freq_dim", 256)),
        text_dim=int(_cfg_value(config, "text_dim", 4096)),
        out_dim=out_dim,
        num_heads=int(_cfg_value(config, "num_heads")),
        num_layers=int(_cfg_value(config, "num_layers")),
        window_size=tuple(_cfg_value(config, "window_size", (-1, -1))),
        qk_norm=bool(_cfg_value(config, "qk_norm", True)),
        cross_attn_norm=bool(_cfg_value(config, "cross_attn_norm", True)),
        eps=float(_cfg_value(config, "eps", 1e-6)),
    )


def load_feature_wan_model(
    checkpoint_dir: str | Path,
    feature_channels: int,
    torch_dtype: torch.dtype | None = None,
    device: str | torch.device = "cpu",
    config=None,
    model_type: str = "ti2v",
) -> "WanModel":
    from wan.modules.model import WanModel

    checkpoint_dir = Path(checkpoint_dir)
    safetensors_files = _safetensors_files(checkpoint_dir)
    has_diffusers_config = (checkpoint_dir / "config.json").exists() or (
        checkpoint_dir / "model_index.json"
    ).exists()

    if has_diffusers_config:
        kwargs = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        model = WanModel.from_pretrained(str(checkpoint_dir), **kwargs)
    elif safetensors_files and config is not None:
        patch_size = tuple(_cfg_value(config, "patch_size", (1, 2, 2)))
        in_dim, out_dim = _infer_safetensors_io_dims(checkpoint_dir, patch_size)
        model = _build_wan_model_from_config(
            config,
            in_dim=in_dim,
            out_dim=out_dim,
            model_type=model_type,
        )
        state = _load_safetensors_state_dict(checkpoint_dir)
        current = model.state_dict()
        compatible = {
            key: value
            for key, value in state.items()
            if key in current and tuple(value.shape) == tuple(current[key].shape)
        }
        skipped = sorted(set(state) - set(compatible))
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        if missing or unexpected or skipped:
            print(
                "loaded safetensors with "
                f"compatible={len(compatible)} skipped={len(skipped)} "
                f"missing={len(missing)} unexpected={len(unexpected)}"
            )
    else:
        kwargs = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        model = WanModel.from_pretrained(str(checkpoint_dir), **kwargs)

    model = adapt_wan_model_channels(model, feature_channels)
    if torch_dtype is not None:
        model = model.to(dtype=torch_dtype)
    return model.to(device)


def set_feature_trainable(model: nn.Module, mode: str = "head") -> None:
    for param in model.parameters():
        param.requires_grad_(False)

    if mode in {"head", "head_lora", "full"}:
        for param in model.patch_embedding.parameters():
            param.requires_grad_(True)
        for param in model.head.parameters():
            param.requires_grad_(True)
    if mode == "head_lora":
        for name, param in model.named_parameters():
            if "lora_a" in name or "lora_b" in name:
                param.requires_grad_(True)
    if mode == "full":
        for param in model.parameters():
            param.requires_grad_(True)


def flow_match_noisy_input(
    clean: torch.Tensor,
    sigmas: torch.Tensor,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return noisy input and flow target for x_t=(1-sigma)x_0+sigma*eps."""

    if clean.dim() != 5:
        raise ValueError(f"expected clean [B, C, T, H, W], got {tuple(clean.shape)}")
    noise = torch.randn_like(clean) if noise is None else noise
    sigmas = sigmas.to(device=clean.device, dtype=clean.dtype).view(-1, 1, 1, 1, 1)
    noisy = (1.0 - sigmas) * clean + sigmas * noise
    target = noise - clean
    return noisy, target


def shifted_timestep(
    t: torch.Tensor,
    effective_dim: int,
    base_dim: int = 4096,
) -> torch.Tensor:
    """Dimension-dependent timestep shift used for high-dimensional DINO latents."""

    if effective_dim <= 0:
        raise ValueError(f"effective_dim must be positive, got {effective_dim}")
    if base_dim <= 0:
        raise ValueError(f"base_dim must be positive, got {base_dim}")
    alpha = math.sqrt(float(effective_dim) / float(base_dim))
    denominator = 1.0 + (alpha - 1.0) * t
    return (alpha * t) / denominator.clamp_min(1e-12)


def x0_from_velocity(
    noisy: torch.Tensor,
    velocity: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Recover x0 from z_t and velocity target v=eps-x0."""

    t = t.to(device=noisy.device, dtype=noisy.dtype).view(-1, 1, 1, 1, 1)
    return noisy - t * velocity


def noise_from_x0(
    noisy: torch.Tensor,
    x0: torch.Tensor,
    t: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Estimate eps from z_t=(1-t)x0+t eps."""

    t = t.to(device=noisy.device, dtype=noisy.dtype).view(-1, 1, 1, 1, 1)
    return (noisy - (1.0 - t) * x0) / t.clamp_min(eps)


def stack_model_output(outputs: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.stack(list(outputs), dim=0)


def load_trainable_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    strict: bool = False,
) -> dict:
    payload = torch.load(checkpoint_path, map_location="cpu")
    state = payload.get("model", payload)
    model.load_state_dict(state, strict=strict)
    return payload if isinstance(payload, dict) else {"model": payload}


def save_experiment_config(config: dict, output_dir: str | Path) -> None:
    path = Path(output_dir) / "feature_wan_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
