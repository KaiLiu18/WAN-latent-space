#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm import tqdm

from wan.features.io import load_tensor, read_manifest, save_tensor
from wan.features.lora import LoRAConfig, inject_lora
from wan.features.modeling import (
    compute_seq_len,
    load_feature_wan_model,
    load_trainable_checkpoint,
    noise_from_x0,
    shifted_timestep,
)
from wan.features.pca import (
    fit_pca,
    load_pca,
    load_stats,
    project_feature_to_rgb,
    temporal_smoothness,
)
from wan.modules.t5 import T5EncoderModel
from wan.utils.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)


class _TI2V5BConfig:
    t5_checkpoint = "models_t5_umt5-xxl-enc-bf16.pth"
    t5_tokenizer = "google/umt5-xxl"
    t5_dtype = torch.bfloat16
    text_len = 512
    num_train_timesteps = 1000
    sample_neg_prompt = (
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，"
        "画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
        "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
        "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
        "三条腿，背景人很多，倒着走"
    )
    patch_size = (1, 2, 2)
    dim = 3072
    ffn_dim = 14336
    freq_dim = 256
    num_heads = 24
    num_layers = 30
    window_size = (-1, -1)
    qk_norm = True
    cross_attn_norm = True
    eps = 1e-6


ti2v_5B = _TI2V5BConfig()


def parse_shape(value: str) -> tuple[int, int, int, int]:
    parts = [int(item) for item in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("shape must be C,T,H,W")
    return tuple(parts)


def dtype_from_arg(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def select_manifest_record(manifest: str | Path | None, index: int, sample_id: str | None):
    if manifest is None:
        return None
    records = read_manifest(manifest)
    if sample_id is not None:
        for record in records:
            if record.sample_id == sample_id:
                return record
        raise ValueError(f"sample_id not found in manifest: {sample_id}")
    if index < 0 or index >= len(records):
        raise IndexError(f"index {index} out of range for manifest with {len(records)} records")
    return records[index]


def load_real_feature(args):
    record = select_manifest_record(args.features_manifest, args.index, args.sample_id)
    real_feature_path = args.real_feature
    prompt = args.prompt
    if record is not None:
        real_feature_path = real_feature_path or record.feature_path
        prompt = prompt or record.prompt
    if real_feature_path is None:
        raise ValueError("provide --real-feature or --features-manifest")
    feature = load_tensor(real_feature_path)
    return feature, str(real_feature_path), prompt or "", record


def infer_train_config(feature_checkpoint: str | Path | None, output_dir: str | Path | None) -> dict[str, Any]:
    candidates = []
    if feature_checkpoint is not None:
        candidates.append(Path(feature_checkpoint).parent / "feature_wan_config.json")
    if output_dir is not None:
        candidates.append(Path(output_dir) / "feature_wan_config.json")
    for path in candidates:
        if path.exists():
            return load_json(path)
    return {}


def align_features(real: torch.Tensor, generated: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if real.dim() != 4 or generated.dim() != 4:
        raise ValueError(f"expected [C,T,H,W], got {tuple(real.shape)} and {tuple(generated.shape)}")
    if real.shape[0] != generated.shape[0]:
        raise ValueError(f"channel mismatch: real {real.shape[0]} vs generated {generated.shape[0]}")
    t = min(real.shape[1], generated.shape[1])
    h = min(real.shape[2], generated.shape[2])
    w = min(real.shape[3], generated.shape[3])
    return real[:, :t, :h, :w], generated[:, :t, :h, :w]


@torch.no_grad()
def encode_prompts(text_encoder, prompts, device):
    context = text_encoder(prompts, device)
    return [item.to(device) for item in context]


@torch.no_grad()
def sample_feature(args, feature_shape: tuple[int, int, int, int], prompt: str) -> torch.Tensor:
    if args.feature_checkpoint is None:
        raise ValueError("--feature-checkpoint is required when --generated-feature is not provided")
    if not prompt:
        raise ValueError("prompt is empty; provide --prompt or use a manifest with prompts")

    payload = torch.load(args.feature_checkpoint, map_location="cpu")
    train_args = payload.get("args", {}) if isinstance(payload, dict) else {}
    train_config = infer_train_config(args.feature_checkpoint, args.output_dir)

    patch_size = train_args.get("feature_patch_size") or train_config.get("patch_size") or ti2v_5B.patch_size
    ti2v_5B.patch_size = tuple(int(item) for item in patch_size)

    c, t, h, w = feature_shape
    seq_len = compute_seq_len(feature_shape, ti2v_5B.patch_size)
    effective_dim = c * t * h * w
    prediction_type = args.prediction_type or train_args.get("prediction_type", "velocity")
    use_dimension_shift = (
        args.use_dimension_shift
        if args.use_dimension_shift is not None
        else bool(train_args.get("use_dimension_shift", False))
    )
    dimension_shift_base_dim = int(
        args.dimension_shift_base_dim
        or train_args.get("dimension_shift_base_dim", 4096)
    )
    device = torch.device(args.device)
    param_dtype = dtype_from_arg(args.dtype)

    model = load_feature_wan_model(
        args.checkpoint_dir,
        feature_channels=c,
        torch_dtype=param_dtype,
        device=device,
        config=ti2v_5B,
        model_type="ti2v",
    )
    if train_args.get("train_mode") == "head_lora":
        inject_lora(
            model,
            LoRAConfig(
                rank=int(train_args.get("lora_rank", 8)),
                alpha=float(train_args.get("lora_alpha", 8.0)),
            ),
        )
        model = model.to(device=device, dtype=param_dtype)
    load_trainable_checkpoint(model, args.feature_checkpoint, strict=False)
    model.eval()

    text_root = Path(args.text_checkpoint_dir or args.checkpoint_dir)
    text_encoder = T5EncoderModel(
        text_len=ti2v_5B.text_len,
        dtype=ti2v_5B.t5_dtype,
        device=torch.device("cpu"),
        checkpoint_path=str(text_root / args.t5_checkpoint),
        tokenizer_path=str(text_root / args.t5_tokenizer),
    )
    text_encoder.model.eval().requires_grad_(False).to(device)
    context = encode_prompts(text_encoder, [prompt], device)
    context_null = encode_prompts(text_encoder, [args.negative_prompt], device)

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    latents = torch.randn(c, t, h, w, generator=generator, device=device)

    with torch.amp.autocast("cuda", dtype=param_dtype, enabled=device.type == "cuda"):
        if prediction_type == "x0":
            raw_times = torch.linspace(1.0, 0.0, args.sampling_steps + 1, device=device)
            times = (
                shifted_timestep(raw_times, effective_dim, dimension_shift_base_dim)
                if use_dimension_shift
                else raw_times
            )
            for idx in tqdm(range(args.sampling_steps), desc="sample feature Wan"):
                t_cur = times[idx]
                t_next = times[idx + 1]
                t_batch = (t_cur * ti2v_5B.num_train_timesteps).view(1)
                pred_cond = model([latents], t=t_batch, context=context, seq_len=seq_len)[0]
                pred_null = model([latents], t=t_batch, context=context_null, seq_len=seq_len)[0]
                x0_pred = pred_null + args.guide_scale * (pred_cond - pred_null)
                if idx == args.sampling_steps - 1 or float(t_next) <= 0.0:
                    latents = x0_pred
                else:
                    eps = noise_from_x0(latents.unsqueeze(0), x0_pred.unsqueeze(0), t_cur.view(1))[0]
                    latents = (1.0 - t_next) * x0_pred + t_next * eps
        else:
            scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=ti2v_5B.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            sampling_sigmas = get_sampling_sigmas(args.sampling_steps, args.shift)
            timesteps, _ = retrieve_timesteps(scheduler, device=device, sigmas=sampling_sigmas)
            for timestep in tqdm(timesteps, desc="sample feature Wan"):
                t_batch = torch.tensor([timestep], device=device)
                pred_cond = model([latents], t=t_batch, context=context, seq_len=seq_len)[0]
                pred_null = model([latents], t=t_batch, context=context_null, seq_len=seq_len)[0]
                pred = pred_null + args.guide_scale * (pred_cond - pred_null)
                latents = scheduler.step(
                    pred.unsqueeze(0),
                    timestep,
                    latents.unsqueeze(0),
                    return_dict=False,
                    generator=generator,
                )[0].squeeze(0)

    generated = latents.float().cpu()
    if args.stats:
        generated = load_stats(args.stats).denormalize(generated)
    return generated


def choose_projector(args, real: torch.Tensor, generated: torch.Tensor | None):
    if args.pca_mode == "file" or (args.pca_mode == "auto" and args.pca):
        if not args.pca:
            raise ValueError("--pca is required for --pca-mode file")
        return load_pca(args.pca), "file"
    if args.pca_mode == "joint" or (args.pca_mode == "auto" and generated is not None):
        return fit_pca([real, generated], max_samples=args.max_pca_samples), "joint"
    return fit_pca([real], max_samples=args.max_pca_samples), "real"


def resize_rgb(rgb: torch.Tensor, scale: int, interpolation: str) -> torch.Tensor:
    video = rgb.permute(0, 3, 1, 2).float()
    if scale > 1:
        mode = "nearest" if interpolation == "nearest" else "bilinear"
        kwargs = {} if mode == "nearest" else {"align_corners": False}
        video = F.interpolate(video, scale_factor=scale, mode=mode, **kwargs)
    return video.permute(0, 2, 3, 1).clamp(0, 1)


def to_uint8_frames(rgb: torch.Tensor, scale: int, interpolation: str):
    rgb = resize_rgb(rgb, scale=scale, interpolation=interpolation)
    return rgb.mul(255).byte().cpu().numpy()


def error_to_rgb(error: torch.Tensor) -> torch.Tensor:
    if error.dim() != 3:
        raise ValueError(f"expected [T,H,W] error, got {tuple(error.shape)}")
    lo = torch.quantile(error.flatten(), 0.02)
    hi = torch.quantile(error.flatten(), 0.98).clamp_min(lo + 1e-6)
    x = ((error - lo) / (hi - lo)).clamp(0, 1)
    r = (1.5 * x).clamp(0, 1)
    g = (1.5 * (1 - (x - 0.5).abs() * 2)).clamp(0, 1)
    b = (1.5 * (1 - x)).clamp(0, 1)
    return torch.stack([r, g, b], dim=-1)


def add_label(frame, label: str, band: int = 28):
    image = Image.fromarray(frame)
    canvas = Image.new("RGB", (image.width, image.height + band), (0, 0, 0))
    canvas.paste(image, (0, band))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), label, fill=(255, 255, 255))
    return canvas


def write_video(frames, path: str | Path, fps: int):
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(frame.convert("RGB") if isinstance(frame, Image.Image) else frame) for frame in frames]
    if not arrays:
        raise ValueError(f"no frames to write: {path}")

    try:
        import cv2

        height, width = arrays[0].shape[:2]
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("cv2.VideoWriter failed to open")
        try:
            for frame in arrays:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        return
    except Exception:
        import imageio.v2 as imageio

        try:
            imageio.mimsave(str(path), arrays, fps=fps, macro_block_size=None)
        except TypeError as exc:
            if "macro_block_size" not in str(exc):
                raise
            imageio.mimsave(str(path), arrays, fps=fps)


def write_labeled_video(columns: list[tuple[str, Any]], path: str | Path, fps: int):
    total = min(len(frames) for _, frames in columns)
    out = []
    for idx in range(total):
        labeled = [add_label(frames[idx], label) for label, frames in columns]
        width = sum(image.width for image in labeled)
        height = max(image.height for image in labeled)
        canvas = Image.new("RGB", (width, height), (0, 0, 0))
        x = 0
        for image in labeled:
            canvas.paste(image, (x, 0))
            x += image.width
        out.append(canvas)
    write_video(out, path, fps=fps)


def write_contact_sheet(columns: list[tuple[str, Any]], path: str | Path, max_frames: int = 6):
    total = min(len(frames) for _, frames in columns)
    if total <= 0:
        return
    if total <= max_frames:
        indices = list(range(total))
    else:
        indices = torch.linspace(0, total - 1, max_frames).round().long().tolist()
    rows = []
    for idx in indices:
        labeled = [add_label(frames[idx], f"{label} t={idx}") for label, frames in columns]
        width = sum(image.width for image in labeled)
        height = max(image.height for image in labeled)
        row = Image.new("RGB", (width, height), (0, 0, 0))
        x = 0
        for image in labeled:
            row.paste(image, (x, 0))
            x += image.width
        rows.append(row)
    width = max(row.width for row in rows)
    height = sum(row.height for row in rows)
    sheet = Image.new("RGB", (width, height), (0, 0, 0))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def compute_metrics(real: torch.Tensor, generated: torch.Tensor) -> dict[str, Any]:
    diff = generated - real
    flat_real = real.permute(1, 2, 3, 0).reshape(-1, real.shape[0]).float()
    flat_gen = generated.permute(1, 2, 3, 0).reshape(-1, generated.shape[0]).float()
    per_frame_rmse = diff.square().mean(dim=(0, 2, 3)).sqrt()
    cosine = F.cosine_similarity(flat_real, flat_gen, dim=1)
    return {
        "mse": float(diff.square().mean().item()),
        "rmse": float(diff.square().mean().sqrt().item()),
        "mae": float(diff.abs().mean().item()),
        "cosine_mean": float(cosine.mean().item()),
        "cosine_std": float(cosine.std().item()),
        "per_frame_rmse": [float(item) for item in per_frame_rmse.tolist()],
        "real_temporal_smoothness": float(temporal_smoothness(real)),
        "generated_temporal_smoothness": float(temporal_smoothness(generated)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize and compare real/generated DINO feature videos.")
    parser.add_argument("--features-manifest", default=None, help="Feature JSONL. Used to pick the real feature and prompt.")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--real-feature", default=None)
    parser.add_argument("--generated-feature", default=None)
    parser.add_argument("--feature-checkpoint", default=None, help="Wan feature checkpoint. If set, generated feature is sampled first.")
    parser.add_argument("--checkpoint-dir", default="/mnt/project/world_model/starVLA_storage/diffsynth_models/Wan-AI/Wan2.2-TI2V-5B")
    parser.add_argument("--text-checkpoint-dir", default="/mnt/project/world_model/starVLA_storage/diffsynth_models/Wan-AI/Wan2.1-I2V-14B-480P")
    parser.add_argument("--feature-shape", type=parse_shape, default=None, help="C,T,H,W. Defaults to real feature shape.")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--negative-prompt", default=ti2v_5B.sample_neg_prompt)
    parser.add_argument("--t5-checkpoint", default=ti2v_5B.t5_checkpoint)
    parser.add_argument("--t5-tokenizer", default=ti2v_5B.t5_tokenizer)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--sampling-steps", type=int, default=30)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--guide-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prediction-type", default=None, choices=["x0", "velocity"])
    parser.add_argument("--use-dimension-shift", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dimension-shift-base-dim", type=int, default=None)
    parser.add_argument("--stats", default=None)
    parser.add_argument("--pca", default=None)
    parser.add_argument("--pca-mode", default="auto", choices=["auto", "file", "joint", "real"])
    parser.add_argument("--max-pca-samples", type=int, default=200_000)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--scale", type=int, default=16)
    parser.add_argument("--interpolation", default="nearest", choices=["nearest", "bilinear"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    real, real_path, prompt, record = load_real_feature(args)
    feature_shape = args.feature_shape or tuple(real.shape)
    if tuple(real.shape) != feature_shape:
        real = real[:, : feature_shape[1], : feature_shape[2], : feature_shape[3]]

    generated = None
    generated_path = args.generated_feature
    if args.generated_feature:
        generated = load_tensor(args.generated_feature)
    elif args.feature_checkpoint:
        generated = sample_feature(args, feature_shape, prompt)
        generated_path = str(output_dir / "generated_feature.pt")
        save_tensor(
            generated,
            generated_path,
            metadata={
                "prompt": prompt,
                "negative_prompt": args.negative_prompt,
                "feature_checkpoint": args.feature_checkpoint,
                "seed": args.seed,
                "sampling_steps": args.sampling_steps,
                "guide_scale": args.guide_scale,
                "shift": args.shift,
            },
        )
        print(f"wrote {generated_path}")

    projector, projector_mode = choose_projector(args, real, generated)
    real_rgb = project_feature_to_rgb(real, projector)
    real_frames = to_uint8_frames(real_rgb, args.scale, args.interpolation)
    write_video(list(real_frames), output_dir / "real_pca.mp4", fps=args.fps)

    metrics: dict[str, Any] = {
        "real_feature": real_path,
        "generated_feature": generated_path,
        "prompt": prompt,
        "sample_id": None if record is None else record.sample_id,
        "video_path": None if record is None else record.video_path,
        "real_shape": list(real.shape),
        "pca_mode": projector_mode,
        "pca_explained_variance": [float(item) for item in projector.explained_variance.tolist()],
    }

    if generated is not None:
        real_cmp, gen_cmp = align_features(real, generated)
        gen_rgb = project_feature_to_rgb(gen_cmp, projector)
        real_cmp_rgb = project_feature_to_rgb(real_cmp, projector)
        err = (gen_cmp - real_cmp).square().mean(dim=0).sqrt()
        err_rgb = error_to_rgb(err)

        real_cmp_frames = to_uint8_frames(real_cmp_rgb, args.scale, args.interpolation)
        gen_frames = to_uint8_frames(gen_rgb, args.scale, args.interpolation)
        err_frames = to_uint8_frames(err_rgb, args.scale, "bilinear")

        write_video(list(gen_frames), output_dir / "generated_pca.mp4", fps=args.fps)
        write_video(list(err_frames), output_dir / "error_heatmap.mp4", fps=args.fps)
        columns = [("real", real_cmp_frames), ("generated", gen_frames), ("error", err_frames)]
        write_labeled_video(columns, output_dir / "comparison.mp4", fps=args.fps)
        write_contact_sheet(columns, output_dir / "comparison_frames.png")
        metrics.update({"generated_shape": list(generated.shape), **compute_metrics(real_cmp, gen_cmp)})
    else:
        columns = [("real", real_frames)]
        write_labeled_video(columns, output_dir / "comparison.mp4", fps=args.fps)
        write_contact_sheet(columns, output_dir / "comparison_frames.png")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"wrote {output_dir / 'real_pca.mp4'}")
    if generated is not None:
        print(f"wrote {output_dir / 'generated_pca.mp4'}")
        print(f"wrote {output_dir / 'error_heatmap.mp4'}")
    print(f"wrote {output_dir / 'comparison.mp4'}")
    print(f"wrote {output_dir / 'comparison_frames.png'}")
    print(f"wrote {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
