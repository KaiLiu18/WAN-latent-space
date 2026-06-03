from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F


@dataclass
class FeatureStats:
    mean: torch.Tensor
    std: torch.Tensor
    eps: float = 1e-6

    def normalize(self, feature: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=feature.device, dtype=feature.dtype)
        std = self.std.to(device=feature.device, dtype=feature.dtype)
        return (feature - mean[:, None, None, None]) / std[:, None, None, None].clamp_min(
            self.eps
        )

    def denormalize(self, feature: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=feature.device, dtype=feature.dtype)
        std = self.std.to(device=feature.device, dtype=feature.dtype)
        return feature * std[:, None, None, None].clamp_min(self.eps) + mean[
            :, None, None, None
        ]


@dataclass
class PCAProjector:
    mean: torch.Tensor
    components: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    explained_variance: torch.Tensor


def _flatten_feature(feature: torch.Tensor) -> torch.Tensor:
    if feature.dim() != 4:
        raise ValueError(f"expected [C, T, H, W], got {tuple(feature.shape)}")
    return feature.permute(1, 2, 3, 0).reshape(-1, feature.shape[0]).float()


def sample_feature_rows(
    features: Iterable[torch.Tensor],
    max_samples: int = 200_000,
    seed: int = 0,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    chunks = []
    remaining = max_samples
    for feature in features:
        flat = _flatten_feature(feature.cpu())
        take = min(remaining, flat.shape[0])
        if take <= 0:
            break
        if take < flat.shape[0]:
            idx = torch.randperm(flat.shape[0], generator=generator)[:take]
            flat = flat[idx]
        chunks.append(flat)
        remaining -= take
    if not chunks:
        raise ValueError("no feature samples were provided")
    return torch.cat(chunks, dim=0)


def fit_feature_stats(features: Iterable[torch.Tensor], eps: float = 1e-6) -> FeatureStats:
    total = 0
    sum_x = None
    sum_x2 = None
    for feature in features:
        flat = _flatten_feature(feature.cpu())
        if sum_x is None:
            sum_x = flat.sum(dim=0)
            sum_x2 = flat.square().sum(dim=0)
        else:
            sum_x += flat.sum(dim=0)
            sum_x2 += flat.square().sum(dim=0)
        total += flat.shape[0]
    if total == 0 or sum_x is None or sum_x2 is None:
        raise ValueError("no feature samples were provided")
    mean = sum_x / total
    var = (sum_x2 / total - mean.square()).clamp_min(0)
    return FeatureStats(mean=mean, std=var.sqrt().clamp_min(eps), eps=eps)


def fit_pca(
    features: Iterable[torch.Tensor],
    max_samples: int = 200_000,
    seed: int = 0,
    quantile: float = 0.01,
) -> PCAProjector:
    samples = sample_feature_rows(features, max_samples=max_samples, seed=seed)
    mean = samples.mean(dim=0)
    centered = samples - mean
    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:3].contiguous()
    projected = centered @ components.t()
    lo = torch.quantile(projected, quantile, dim=0)
    hi = torch.quantile(projected, 1.0 - quantile, dim=0)
    explained = singular_values[:3].square()
    explained = explained / singular_values.square().sum().clamp_min(1e-12)
    return PCAProjector(
        mean=mean,
        components=components,
        lo=lo,
        hi=hi.clamp_min(lo + 1e-6),
        explained_variance=explained,
    )


def save_stats(stats: FeatureStats, path: str | Path) -> None:
    torch.save({"mean": stats.mean.cpu(), "std": stats.std.cpu(), "eps": stats.eps}, path)


def load_stats(path: str | Path) -> FeatureStats:
    payload = torch.load(path, map_location="cpu")
    return FeatureStats(mean=payload["mean"], std=payload["std"], eps=payload.get("eps", 1e-6))


def save_pca(projector: PCAProjector, path: str | Path) -> None:
    torch.save(
        {
            "mean": projector.mean.cpu(),
            "components": projector.components.cpu(),
            "lo": projector.lo.cpu(),
            "hi": projector.hi.cpu(),
            "explained_variance": projector.explained_variance.cpu(),
        },
        path,
    )


def load_pca(path: str | Path) -> PCAProjector:
    payload = torch.load(path, map_location="cpu")
    return PCAProjector(
        mean=payload["mean"],
        components=payload["components"],
        lo=payload["lo"],
        hi=payload["hi"],
        explained_variance=payload["explained_variance"],
    )


def project_feature_to_rgb(feature: torch.Tensor, projector: PCAProjector) -> torch.Tensor:
    flat = _flatten_feature(feature.cpu())
    projected = (flat - projector.mean) @ projector.components.t()
    rgb = (projected - projector.lo) / (projector.hi - projector.lo).clamp_min(1e-6)
    rgb = rgb.clamp(0, 1)
    _, t, h, w = feature.shape
    return rgb.reshape(t, h, w, 3)


def write_rgb_video(
    rgb: torch.Tensor,
    path: str | Path,
    fps: int = 8,
    scale: int = 16,
) -> None:
    if rgb.dim() != 4 or rgb.shape[-1] != 3:
        raise ValueError(f"expected [T, H, W, 3], got {tuple(rgb.shape)}")
    import imageio.v2 as imageio

    video = rgb.permute(0, 3, 1, 2)
    if scale > 1:
        video = F.interpolate(video, scale_factor=scale, mode="nearest")
    frames = video.permute(0, 2, 3, 1).mul(255).byte().cpu().numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), list(frames), fps=fps, macro_block_size=None)


def temporal_smoothness(feature: torch.Tensor) -> float:
    if feature.shape[1] < 2:
        return 0.0
    return (feature[:, 1:] - feature[:, :-1]).square().mean().sqrt().item()
