from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])


def _normalize_image_batch(frames: torch.Tensor) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(frames).view(1, 3, 1, 1)
    std = IMAGENET_STD.to(frames).view(1, 3, 1, 1)
    return (frames - mean) / std


def resize_feature_grid(
    feature: torch.Tensor,
    target_grid: tuple[int, int, int] | None,
) -> torch.Tensor:
    if target_grid is None:
        return feature
    feature_5d = feature.unsqueeze(0)
    resized = F.interpolate(
        feature_5d,
        size=target_grid,
        mode="trilinear",
        align_corners=False,
    )
    return resized.squeeze(0)


def _as_feature_grid(
    tokens: torch.Tensor,
    frames: int,
    height: int,
    width: int,
    patch_size: int,
    tubelet_size: int = 1,
) -> torch.Tensor:
    """Convert [B, N, C] tokens to [C, T, H, W]."""

    batch, num_tokens, channels = tokens.shape
    grid_t = max(1, frames // tubelet_size)
    grid_h = height // patch_size
    grid_w = width // patch_size
    expected = grid_t * grid_h * grid_w
    if num_tokens == expected + 1:
        tokens = tokens[:, 1:]
        num_tokens -= 1
    if num_tokens != expected:
        # Fall back to a spatial-only interpretation for image encoders.
        grid_t = batch
        expected = grid_t * grid_h * grid_w
        tokens = tokens.reshape(1, expected, channels)
    return tokens.reshape(1, grid_t, grid_h, grid_w, channels)[0].permute(3, 0, 1, 2)


@dataclass
class ExtractorConfig:
    name: str
    model_name: str
    input_size: tuple[int, int] | None = (384, 384)
    target_grid: tuple[int, int, int] | None = None
    batch_size: int = 8
    dtype: torch.dtype = torch.float32
    device: str = "cuda"


class DINOv2FeatureExtractor:
    def __init__(self, config: ExtractorConfig):
        self.config = config
        self.patch_size = 14
        self.model = torch.hub.load("facebookresearch/dinov2", config.model_name)
        if isinstance(self.model, (tuple, list)):
            self.model = self.model[0]
        self.model.eval().requires_grad_(False).to(config.device)

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        frames = frames.to(self.config.device, dtype=self.config.dtype)
        if self.config.input_size is not None:
            frames = F.interpolate(
                frames,
                size=self.config.input_size,
                mode="bilinear",
                align_corners=False,
            )
        chunks = []
        for start in range(0, frames.shape[0], self.config.batch_size):
            batch = _normalize_image_batch(frames[start : start + self.config.batch_size])
            if hasattr(self.model, "forward_features"):
                out = self.model.forward_features(batch)
            else:
                out = self.model(batch)
            if isinstance(out, dict):
                tokens = out.get("x_norm_patchtokens")
                if tokens is None:
                    tokens = out.get("patch_tokens")
                if tokens is None:
                    raise ValueError(f"cannot find patch tokens in DINO output: {out.keys()}")
            else:
                tokens = out
            chunks.append(tokens)
        tokens = torch.cat(chunks, dim=0)
        feature = _as_feature_grid(
            tokens,
            frames=frames.shape[0],
            height=frames.shape[-2],
            width=frames.shape[-1],
            patch_size=self.patch_size,
            tubelet_size=1,
        )
        return resize_feature_grid(feature.float().cpu(), self.config.target_grid)


class DINOv3FeatureExtractor:
    def __init__(self, config: ExtractorConfig):
        self.config = config
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError("DINOv3 extraction requires transformers to be installed") from exc

        model_path = Path(config.model_name)
        self.model = AutoModel.from_pretrained(
            config.model_name,
            local_files_only=model_path.exists(),
        )
        self.model.eval().requires_grad_(False).to(config.device)
        self.patch_size = int(getattr(self.model.config, "patch_size", 16))
        self.num_prefix_tokens = 1 + int(getattr(self.model.config, "num_register_tokens", 0))

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        frames = frames.to(self.config.device, dtype=self.config.dtype)
        if self.config.input_size is not None:
            frames = F.interpolate(
                frames,
                size=self.config.input_size,
                mode="bilinear",
                align_corners=False,
            )
        chunks = []
        for start in range(0, frames.shape[0], self.config.batch_size):
            batch = _normalize_image_batch(frames[start : start + self.config.batch_size])
            out = self.model(pixel_values=batch)
            if hasattr(out, "last_hidden_state"):
                tokens = out.last_hidden_state
            elif isinstance(out, dict) and "last_hidden_state" in out:
                tokens = out["last_hidden_state"]
            else:
                raise ValueError(f"cannot find last_hidden_state in DINOv3 output: {type(out)}")
            tokens = tokens[:, self.num_prefix_tokens :]
            chunks.append(tokens)
        tokens = torch.cat(chunks, dim=0)
        feature = _as_feature_grid(
            tokens,
            frames=frames.shape[0],
            height=frames.shape[-2],
            width=frames.shape[-1],
            patch_size=self.patch_size,
            tubelet_size=1,
        )
        return resize_feature_grid(feature.float().cpu(), self.config.target_grid)


class VJEPA2FeatureExtractor:
    def __init__(self, config: ExtractorConfig):
        self.config = config
        self.patch_size = 16
        self.tubelet_size = 2
        self.processor = None
        try:
            self.processor = torch.hub.load("facebookresearch/vjepa2", "vjepa2_preprocessor")
        except Exception:
            self.processor = None
        self.model = torch.hub.load("facebookresearch/vjepa2", config.model_name)
        if isinstance(self.model, (tuple, list)):
            self.model = self.model[0]
        self.model.eval().requires_grad_(False).to(config.device)

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        frames = frames.to(self.config.device, dtype=self.config.dtype)
        frames = F.interpolate(
            frames,
            size=self.config.input_size,
            mode="bilinear",
            align_corners=False,
        )
        if self.processor is not None:
            try:
                model_input = self.processor(frames)
            except TypeError:
                model_input = None
        else:
            model_input = None

        if model_input is None:
            video = _normalize_image_batch(frames).permute(1, 0, 2, 3).unsqueeze(0)
            model_input = video
        if isinstance(model_input, dict):
            model_input = {
                key: value.to(self.config.device)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in model_input.items()
            }
            out = self.model(**model_input)
        else:
            out = self.model(model_input.to(self.config.device))

        if isinstance(out, dict):
            tokens = out.get("last_hidden_state")
            if tokens is None:
                tokens = out.get("x_norm_patchtokens")
            if tokens is None:
                tokens = out.get("patch_tokens")
            if tokens is None:
                raise ValueError(f"cannot find tokens in V-JEPA output: {out.keys()}")
        elif hasattr(out, "last_hidden_state"):
            tokens = out.last_hidden_state
        else:
            tokens = out
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(0)
        feature = _as_feature_grid(
            tokens,
            frames=frames.shape[0],
            height=self.config.input_size[0],
            width=self.config.input_size[1],
            patch_size=self.patch_size,
            tubelet_size=self.tubelet_size,
        )
        return resize_feature_grid(feature.float().cpu(), self.config.target_grid)


def build_extractor(config: ExtractorConfig):
    name = config.name.lower()
    if name in {"dino", "dinov2"}:
        return DINOv2FeatureExtractor(config)
    if name in {"dinov3"}:
        return DINOv3FeatureExtractor(config)
    if name in {"vjepa", "vjepa2", "vjepa2.1"}:
        return VJEPA2FeatureExtractor(config)
    raise ValueError(f"unknown feature extractor: {config.name}")
