#!/usr/bin/env python3
"""Run Wan2.2 VAE encode/decode round trips on video clips."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import time
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
import torchvision


DEFAULT_CKPT = "/mnt/home/pretrained/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Encode and decode videos with Wan2.2's high-compression VAE."
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CKPT,
        help="Path to Wan2.2_VAE.pth.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/vae_roundtrip",
        help="Directory for videos, snapshots, and metrics.",
    )
    parser.add_argument(
        "--video",
        action="append",
        required=True,
        help="Video path, or label=/path/to/video.mp4. Repeat for multiple videos.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=49,
        help="Number of frames to process. Must be 4n+1 for Wan VAE.",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Torch device.",
    )
    parser.add_argument(
        "--dtype",
        choices=("fp32", "fp16", "bf16"),
        default="fp32",
        help="Autocast dtype passed into Wan2_2_VAE.",
    )
    parser.add_argument(
        "--resize-multiple",
        type=int,
        default=16,
        help="Center-crop H/W down to this multiple; use 1 to disable.",
    )
    parser.add_argument(
        "--comparison-suffix",
        default="_orig_vs_recon.mp4",
        help="Suffix for side-by-side comparison videos.",
    )
    return parser.parse_args()


def load_wan22_vae_class(repo_root: Path):
    vae_file = repo_root / "wan" / "modules" / "vae2_2.py"
    spec = importlib.util.spec_from_file_location("wan2_2_vae_direct", vae_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec for {vae_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Wan2_2_VAE


def dtype_from_name(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def parse_video_arg(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, path = value.split("=", 1)
    else:
        path = value
        label = Path(path).stem
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
    if not label:
        label = Path(path).stem
    return label, Path(path)


def metadata(path: Path) -> dict:
    try:
        meta = dict(iio.immeta(path))
    except Exception:
        meta = {}
    return {
        "fps": float(meta.get("fps", 10.0) or 10.0),
        "duration": meta.get("duration"),
        "codec": meta.get("codec"),
        "video_format": meta.get("video_format"),
    }


def read_clip(
    path: Path,
    frames: int,
    start_frame: int,
    stride: int,
    resize_multiple: int,
) -> torch.Tensor:
    if frames < 1 or (frames - 1) % 4 != 0:
        raise ValueError("--frames must be 4n+1, e.g. 49, 81, or 121")
    if start_frame < 0:
        raise ValueError("--start-frame must be non-negative")
    if stride < 1:
        raise ValueError("--stride must be positive")

    selected = []
    next_index = start_frame
    for index, frame in enumerate(iio.imiter(path)):
        if index < next_index:
            continue
        selected.append(np.asarray(frame))
        if len(selected) == frames:
            break
        next_index += stride

    if len(selected) != frames:
        raise RuntimeError(
            f"{path} yielded {len(selected)} frames, expected {frames}. "
            "Reduce --frames or --start-frame."
        )

    array = np.stack(selected, axis=0)
    tensor = torch.from_numpy(array).permute(3, 0, 1, 2).float().div_(255.0)

    if resize_multiple > 1:
        _, _, h, w = tensor.shape
        crop_h = h - (h % resize_multiple)
        crop_w = w - (w % resize_multiple)
        if crop_h != h or crop_w != w:
            top = (h - crop_h) // 2
            left = (w - crop_w) // 2
            tensor = tensor[:, :, top : top + crop_h, left : left + crop_w]

    return tensor.mul_(2.0).sub_(1.0).contiguous()


def write_video(path: Path, video: torch.Tensor, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = video.clamp(-1, 1).add(1).mul(127.5).round()
    frames = frames.to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    height, width = frames.shape[1:3]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def save_snapshot(path: Path, original: torch.Tensor, recon: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    original_01 = original.clamp(-1, 1).add(1).div(2)
    recon_01 = recon.clamp(-1, 1).add(1).div(2)
    diff = (original_01 - recon_01).abs().mul(4).clamp(0, 1)
    t = original.shape[1]
    frame_ids = sorted(set([0, t // 2, t - 1]))
    tiles = []
    for tensor in (original_01, recon_01, diff):
        for frame_id in frame_ids:
            tiles.append(tensor[:, frame_id])
    grid = torchvision.utils.make_grid(torch.stack(tiles), nrow=len(frame_ids))
    torchvision.utils.save_image(grid, path)


def reconstruction_metrics(original: torch.Tensor, recon: torch.Tensor) -> dict:
    original_01 = original.clamp(-1, 1).add(1).div(2)
    recon_01 = recon.clamp(-1, 1).add(1).div(2)
    diff = original_01 - recon_01
    mse = float(diff.pow(2).mean().item())
    mae = float(diff.abs().mean().item())
    psnr = float("inf") if mse == 0 else -10.0 * math.log10(mse)
    return {
        "mse": mse,
        "mae": mae,
        "psnr_db": psnr,
        "max_abs": float(diff.abs().max().item()),
    }


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {checkpoint}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    vae_cls = load_wan22_vae_class(repo_root)
    vae = vae_cls(
        vae_pth=str(checkpoint),
        dtype=dtype_from_name(args.dtype),
        device=str(device),
    )

    rows = []
    for item in args.video:
        label, path = parse_video_arg(item)
        if not path.is_file():
            raise FileNotFoundError(path)

        meta = metadata(path)
        original = read_clip(
            path,
            frames=args.frames,
            start_frame=args.start_frame,
            stride=args.stride,
            resize_multiple=args.resize_multiple,
        )
        original_device = original.to(device, non_blocking=True)

        cuda_sync(device)
        start = time.perf_counter()
        with torch.inference_mode():
            latent = vae.encode([original_device])[0]
        cuda_sync(device)
        encode_s = time.perf_counter() - start

        start = time.perf_counter()
        with torch.inference_mode():
            recon = vae.decode([latent])[0].cpu()
        cuda_sync(device)
        decode_s = time.perf_counter() - start

        original_cpu = original.cpu()
        metrics = reconstruction_metrics(original_cpu, recon)

        recon_path = output_dir / f"{label}_recon.mp4"
        comparison_path = output_dir / f"{label}{args.comparison_suffix}"
        snapshot_path = output_dir / f"{label}_snapshot.png"

        write_video(recon_path, recon, meta["fps"])
        write_video(comparison_path, torch.cat([original_cpu, recon], dim=3), meta["fps"])
        save_snapshot(snapshot_path, original_cpu, recon)

        row = {
            "label": label,
            "source": str(path),
            "frames": args.frames,
            "start_frame": args.start_frame,
            "stride": args.stride,
            "fps": meta["fps"],
            "source_duration": meta["duration"],
            "source_codec": meta["codec"],
            "shape_cthw": list(original_cpu.shape),
            "latent_shape": list(latent.shape),
            "encode_s": encode_s,
            "decode_s": decode_s,
            "recon_video": str(recon_path),
            "comparison_video": str(comparison_path),
            "snapshot": str(snapshot_path),
            **metrics,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=True), flush=True)

        del original, original_device, latent, recon, original_cpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with (output_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "summary.json").open("w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
