#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm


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
from wan.features.io import save_tensor
from wan.features.lora import LoRAConfig, inject_lora
from wan.features.modeling import (
    compute_seq_len,
    load_feature_wan_model,
    load_trainable_checkpoint,
    noise_from_x0,
    shifted_timestep,
)
from wan.features.pca import (
    load_pca,
    load_stats,
    project_feature_to_rgb,
    temporal_smoothness,
    write_rgb_video,
)
from wan.modules.t5 import T5EncoderModel
from wan.utils.fm_solvers import FlowDPMSolverMultistepScheduler, get_sampling_sigmas, retrieve_timesteps


def parse_shape(value: str):
    parts = [int(item) for item in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--feature-shape must be C,T,H,W")
    return tuple(parts)


def dtype_from_arg(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


@torch.no_grad()
def encode_prompts(text_encoder, prompts, device):
    context = text_encoder(prompts, device)
    return [item.to(device) for item in context]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample feature latents from a feature-space Wan.")
    parser.add_argument("--checkpoint-dir", required=True, help="Base Wan TI2V checkpoint dir.")
    parser.add_argument("--text-checkpoint-dir", default=None)
    parser.add_argument("--feature-checkpoint", required=True)
    parser.add_argument("--feature-shape", required=True, type=parse_shape)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default=ti2v_5B.sample_neg_prompt)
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
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--scale", type=int, default=16)
    args = parser.parse_args()

    device = torch.device(args.device)
    param_dtype = dtype_from_arg(args.dtype)
    c, t, h, w = args.feature_shape
    payload = torch.load(args.feature_checkpoint, map_location="cpu")
    train_args = payload.get("args", {}) if isinstance(payload, dict) else {}
    patch_size = train_args.get("feature_patch_size") or ti2v_5B.patch_size
    ti2v_5B.patch_size = tuple(int(item) for item in patch_size)
    seq_len = compute_seq_len(args.feature_shape, ti2v_5B.patch_size)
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
        checkpoint_path=str(text_root / ti2v_5B.t5_checkpoint),
        tokenizer_path=str(text_root / ti2v_5B.t5_tokenizer),
    )
    text_encoder.model.eval().requires_grad_(False).to(device)
    context = encode_prompts(text_encoder, [args.prompt], device)
    context_null = encode_prompts(text_encoder, [args.negative_prompt], device)

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    latents = torch.randn(c, t, h, w, generator=generator, device=device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=param_dtype, enabled=device.type == "cuda"):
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

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / "generated_feature.pt"
    save_tensor(
        generated,
        feature_path,
        metadata={
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "prediction_type": prediction_type,
            "use_dimension_shift": use_dimension_shift,
            "dimension_shift_base_dim": dimension_shift_base_dim,
            "feature_shape": list(args.feature_shape),
            "feature_layout": "C,T,H,W",
        },
    )
    print(f"wrote {feature_path}")
    print(f"prediction_type={prediction_type} use_dimension_shift={use_dimension_shift} effective_dim={effective_dim}")
    print(f"feature mean={generated.mean().item():.6f} std={generated.std().item():.6f}")
    print(f"temporal smoothness={temporal_smoothness(generated):.6f}")

    if args.pca:
        rgb = project_feature_to_rgb(generated, load_pca(args.pca))
        video_path = output_dir / "generated_feature_pca.mp4"
        write_rgb_video(rgb, video_path, fps=args.fps, scale=args.scale)
        print(f"wrote {video_path}")


if __name__ == "__main__":
    main()
