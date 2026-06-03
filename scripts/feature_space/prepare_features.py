#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from wan.features.extractors import ExtractorConfig, build_extractor
from wan.features.io import (
    feature_path_for,
    load_tensor,
    load_video_frames,
    read_manifest,
    save_tensor,
    write_manifest,
)
from wan.features.lerobot import build_lerobot_video_records
from wan.features.pca import fit_feature_stats, fit_pca, save_pca, save_stats


def parse_grid(value: str | None):
    if value is None:
        return None
    parts = [int(item) for item in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--target-grid must be T,H,W")
    return tuple(parts)


def parse_size(value: str | None):
    if value is None:
        return None
    lowered = str(value).lower()
    if lowered in {"auto", "default"}:
        return "auto"
    if lowered in {"none", "null", "original"}:
        return None
    parts = [int(item) for item in str(value).split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("size must be H,W, auto, or none")
    return tuple(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract V-JEPA/DINO features for Wan feature-space training."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--manifest", help="JSONL/CSV with video_path,prompt.")
    input_group.add_argument("--lerobot-root", help="LeRobot v2/v3 dataset root.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--extractor", default="vjepa2", choices=["vjepa2", "vjepa2.1", "dino", "dinov2", "dinov3"])
    parser.add_argument(
        "--model-name",
        default=None,
        help="Torch Hub model name or local Hugging Face path. Defaults to vjepa2_1_vit_base_384, dinov2_vitb14, or local DINOv3 ViT-S/16.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frame-num", type=int, default=121)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--sample-stride", type=int, default=None)
    parser.add_argument("--video-size", type=parse_size, default="auto")
    parser.add_argument("--video-backend", default="auto", choices=["auto", "torchcodec", "decord", "opencv", "imageio"])
    parser.add_argument("--pad-to-multiple", type=int, default=None)
    parser.add_argument("--input-size", type=parse_size, default="auto")
    parser.add_argument("--target-grid", type=parse_grid, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--suffix", default=".pt", choices=[".pt", ".safetensors"])
    parser.add_argument("--max-pca-samples", type=int, default=200_000)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--lerobot-video-keys", default=None, help="Comma-separated video keys, e.g. video.cam_high,video.cam_left_wrist.")
    parser.add_argument("--lerobot-mode", default="train", choices=["train", "val", "all"])
    parser.add_argument("--lerobot-val-ratio", type=float, default=0.0)
    parser.add_argument("--lerobot-prompt-key", default=None, help="Optional parquet column to use as prompt.")
    parser.add_argument("--lerobot-default-prompt", default="")
    parser.add_argument("--lerobot-max-samples", type=int, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    feature_dir = output_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    if args.manifest:
        records = read_manifest(args.manifest)
    else:
        video_keys = None
        if args.lerobot_video_keys:
            video_keys = [item.strip() for item in args.lerobot_video_keys.split(",") if item.strip()]
        records = build_lerobot_video_records(
            args.lerobot_root,
            video_keys=video_keys,
            frame_num=args.frame_num,
            frame_stride=args.frame_stride,
            sample_stride=args.sample_stride,
            mode=args.lerobot_mode,
            val_ratio=args.lerobot_val_ratio,
            prompt_key=args.lerobot_prompt_key,
            default_prompt=args.lerobot_default_prompt,
            max_samples=args.lerobot_max_samples,
        )
    if args.model_name is None:
        if args.extractor in {"dino", "dinov2"}:
            args.model_name = "dinov2_vitb14"
        elif args.extractor == "dinov3":
            args.model_name = "/mnt/home/World-Action-Model/pretrained/dinov3-vits16-pretrain-lvd1689m"
        else:
            args.model_name = "vjepa2_1_vit_base_384"
    if args.video_size == "auto":
        args.video_size = None if args.extractor == "dinov3" else (384, 384)
    if args.input_size == "auto":
        args.input_size = None if args.extractor == "dinov3" else (384, 384)
    if args.extractor == "dinov3" and args.pad_to_multiple is None:
        args.pad_to_multiple = 16
    extractor = build_extractor(
        ExtractorConfig(
            name=args.extractor,
            model_name=args.model_name,
            input_size=args.input_size,
            target_grid=args.target_grid,
            batch_size=args.batch_size,
            device=args.device,
        )
    )

    out_records = []
    for idx, record in enumerate(tqdm(records, desc="extract features")):
        out_path = feature_path_for(record, feature_dir, idx, suffix=args.suffix)
        if args.skip_existing and out_path.exists():
            feature = load_tensor(out_path)
        else:
            frames = load_video_frames(
                record.video_path,
                num_frames=args.frame_num,
                size=args.video_size,
                timestamps=record.timestamps,
                video_backend=args.video_backend,
                pad_to_multiple=args.pad_to_multiple,
            )
            feature = extractor(frames)
            save_tensor(
                feature,
                out_path,
                metadata={
                    "prompt": record.prompt,
                    "video_path": record.video_path,
                    "timestamps": record.timestamps,
                    "video_key": record.video_key,
                    "episode_index": record.episode_index,
                    "base_index": record.base_index,
                    "extractor": args.extractor,
                    "model_name": args.model_name,
                },
            )
        record.feature_path = str(out_path)
        out_records.append(record)

    feature_manifest = output_dir / "features_manifest.jsonl"
    write_manifest(out_records, feature_manifest)

    tensors_for_stats = [load_tensor(record.feature_path) for record in out_records]
    stats = fit_feature_stats(tensors_for_stats)
    save_stats(stats, output_dir / "feature_stats.pt")

    tensors_for_pca = [load_tensor(record.feature_path) for record in out_records]
    pca = fit_pca(tensors_for_pca, max_samples=args.max_pca_samples)
    save_pca(pca, output_dir / "feature_pca.pt")

    print(f"wrote feature manifest: {feature_manifest}")
    print(f"feature channels: {stats.mean.numel()}")
    print(f"PCA explained variance: {pca.explained_variance.tolist()}")


if __name__ == "__main__":
    main()
