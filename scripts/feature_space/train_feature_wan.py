#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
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

from wan.features.io import load_tensor, read_manifest
from wan.features.lora import LoRAConfig, inject_lora, trainable_state_dict
from wan.features.modeling import (
    compute_seq_len,
    flow_match_noisy_input,
    load_feature_wan_model,
    save_experiment_config,
    set_feature_trainable,
    shifted_timestep,
    stack_model_output,
    x0_from_velocity,
)
from wan.features.pca import load_stats
from wan.modules.t5 import T5EncoderModel


class FeatureDataset(Dataset):
    def __init__(self, manifest_path: str, stats_path: str | None = None):
        self.records = read_manifest(manifest_path)
        self.stats = load_stats(stats_path) if stats_path else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        feature = load_tensor(record.feature_path)
        if self.stats is not None:
            feature = self.stats.normalize(feature)
        return feature, record.prompt

    @property
    def prompts(self) -> list[str]:
        return [record.prompt for record in self.records]


def collate_features(batch):
    features, prompts = zip(*batch)
    shapes = {tuple(feature.shape) for feature in features}
    if len(shapes) != 1:
        raise ValueError(f"all feature tensors in a batch must share shape, got {shapes}")
    return torch.stack(features), list(prompts)


def dtype_from_arg(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


def parse_patch_size(value: str) -> tuple[int, int, int]:
    parts = [int(item) for item in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("patch size must be T,H,W")
    if any(part <= 0 for part in parts):
        raise argparse.ArgumentTypeError("patch size values must be positive")
    return tuple(parts)


def setup_distributed(device_arg: str) -> tuple[torch.device, int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    if device_arg.startswith("cuda") and torch.cuda.is_available():
        if distributed:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device(device_arg)
    else:
        device = torch.device(device_arg)
    return device, rank, world_size, local_rank, rank == 0


def reduce_mean(value: torch.Tensor, world_size: int) -> torch.Tensor:
    if world_size > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value = value / world_size
    return value


def sample_train_time(batch_size: int, device: torch.device, mode: str) -> torch.Tensor:
    if mode == "uniform":
        return torch.rand(batch_size, device=device)
    if mode == "logit_normal":
        return torch.sigmoid(torch.randn(batch_size, device=device))
    raise ValueError(f"unknown time sampling mode: {mode}")


def feature_cosine(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(pred.flatten(1), target.flatten(1), dim=1).mean()


def feature_norm(feature: torch.Tensor) -> torch.Tensor:
    return feature.flatten(1).norm(dim=1).mean()


def temporal_delta_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[2] < 2:
        return pred.new_zeros(())
    return F.mse_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])


@torch.no_grad()
def encode_prompts(text_encoder, prompts, device):
    context = text_encoder(prompts, device)
    return [item.detach().to(device) for item in context]


@torch.no_grad()
def build_prompt_cache(dataset: FeatureDataset, args, device: torch.device, is_main: bool) -> dict[str, torch.Tensor]:
    text_root = Path(args.text_checkpoint_dir or args.checkpoint_dir)
    text_encoder = T5EncoderModel(
        text_len=ti2v_5B.text_len,
        dtype=ti2v_5B.t5_dtype,
        device=torch.device("cpu"),
        checkpoint_path=str(text_root / args.t5_checkpoint),
        tokenizer_path=str(text_root / args.t5_tokenizer),
    )
    text_encoder.model.eval().requires_grad_(False).to(device)
    unique_prompts = sorted(set(dataset.prompts))
    if is_main:
        print(f"encoding {len(unique_prompts)} unique prompts")
    cache = {}
    for prompt in unique_prompts:
        cache[prompt] = encode_prompts(text_encoder, [prompt], device)[0].cpu()
    del text_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache


def context_from_cache(prompt_cache: dict[str, torch.Tensor], prompts: list[str], device: torch.device):
    return [prompt_cache[prompt].to(device, non_blocking=True) for prompt in prompts]


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def save_checkpoint(model, optimizer, args, output_dir: Path, step: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"feature_wan_step_{step:06d}.pt"
    torch.save(
        {
            "model": trainable_state_dict(unwrap_model(model)),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "args": vars(args),
        },
        path,
    )
    return path


def init_swanlab(args, config: dict, is_main: bool):
    if not is_main or not args.swanlab_project:
        return None
    try:
        import swanlab
    except ImportError:
        print("swanlab is not installed; metrics will only be printed locally")
        return None
    try:
        init_kwargs = {
            "project": args.swanlab_project,
            "experiment_name": args.swanlab_run_name or Path(args.output_dir).name,
            "logdir": args.swanlab_logdir or str(Path(args.output_dir) / "swanlab"),
            "group": args.swanlab_group,
            "config": config,
        }
        if args.swanlab_workspace:
            init_kwargs["workspace"] = args.swanlab_workspace
        if args.swanlab_mode:
            init_kwargs["mode"] = args.swanlab_mode
        swanlab.init(**init_kwargs)
        return swanlab
    except Exception as exc:
        print(f"failed to initialize swanlab: {exc}")
        return None


def log_swanlab(client, metrics: dict, step: int) -> None:
    if client is None:
        return
    try:
        client.log(metrics, step=step)
    except Exception as exc:
        print(f"failed to log swanlab metrics: {exc}")


def finish_swanlab(client) -> None:
    if client is None:
        return
    try:
        client.finish()
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Finetune Wan to predict feature latents.")
    parser.add_argument("--features-manifest", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--text-checkpoint-dir", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stats", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--train-mode", default="head_lora", choices=["head", "head_lora", "full"])
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--t5-checkpoint", default=ti2v_5B.t5_checkpoint)
    parser.add_argument("--t5-tokenizer", default=ti2v_5B.t5_tokenizer)
    parser.add_argument("--swanlab-project", default=None)
    parser.add_argument("--swanlab-workspace", default=None)
    parser.add_argument("--swanlab-run-name", default=None)
    parser.add_argument("--swanlab-logdir", default=None)
    parser.add_argument("--swanlab-group", default="vgm-train")
    parser.add_argument("--swanlab-mode", default=None)
    parser.add_argument("--feature-patch-size", type=parse_patch_size, default=(1, 2, 2))
    parser.add_argument("--prediction-type", default="velocity", choices=["x0", "velocity"])
    parser.add_argument("--time-sampling", default="logit_normal", choices=["uniform", "logit_normal"])
    parser.add_argument("--use-dimension-shift", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dimension-shift-base-dim", type=int, default=4096)
    parser.add_argument("--x0-aux-loss-weight", type=float, default=0.0)
    parser.add_argument("--cosine-aux-loss-weight", type=float, default=0.0)
    parser.add_argument("--norm-aux-loss-weight", type=float, default=0.0)
    parser.add_argument("--temporal-aux-loss-weight", type=float, default=0.0)
    parser.add_argument("--sample-neg-prompt", default=ti2v_5B.sample_neg_prompt)
    args = parser.parse_args()
    ti2v_5B.patch_size = args.feature_patch_size

    device, rank, world_size, local_rank, is_main = setup_distributed(args.device)
    param_dtype = dtype_from_arg(args.dtype)
    dataset = FeatureDataset(args.features_manifest, args.stats)
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=True) if world_size > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=collate_features,
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    if len(loader) == 0:
        raise ValueError("empty training loader; reduce world size or batch size")

    first_feature, _ = dataset[0]
    feature_channels = first_feature.shape[0]
    feature_shape = tuple(first_feature.shape)
    seq_len = compute_seq_len(feature_shape, ti2v_5B.patch_size)
    effective_dim = int(first_feature.numel())
    output_dir = Path(args.output_dir)

    train_config = {
        "feature_channels": feature_channels,
        "feature_shape": list(feature_shape),
        "seq_len": seq_len,
        "effective_dim": effective_dim,
        "patch_size": list(ti2v_5B.patch_size),
        "dataset_size": len(dataset),
        "world_size": world_size,
        "effective_batch_size": args.batch_size * world_size * args.gradient_accumulation,
        "train_args": vars(args),
    }
    if is_main:
        save_experiment_config(train_config, output_dir)
    swanlab_client = init_swanlab(args, train_config, is_main)

    prompt_cache = build_prompt_cache(dataset, args, device, is_main)
    if world_size > 1:
        dist.barrier()

    model = load_feature_wan_model(
        args.checkpoint_dir,
        feature_channels=feature_channels,
        torch_dtype=param_dtype,
        device=device,
        config=ti2v_5B,
        model_type="ti2v",
    )
    if args.train_mode == "head_lora":
        replaced = inject_lora(model, LoRAConfig(rank=args.lora_rank, alpha=args.lora_alpha))
        model = model.to(device=device, dtype=param_dtype)
        if is_main:
            print(f"injected LoRA into {len(replaced)} linear layers")
    set_feature_trainable(model, args.train_mode)
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        raise ValueError("no trainable parameters were selected")
    model.train()
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)

    step = 0
    epoch = 0
    progress = tqdm(total=args.steps, desc="train feature Wan", disable=not is_main)
    try:
        while step < args.steps:
            if sampler is not None:
                sampler.set_epoch(epoch)
            for clean, prompts in loader:
                clean = clean.to(device=device, dtype=torch.float32, non_blocking=True)
                raw_t = sample_train_time(clean.shape[0], device, args.time_sampling)
                train_t = (
                    shifted_timestep(raw_t, effective_dim, args.dimension_shift_base_dim)
                    if args.use_dimension_shift
                    else raw_t
                )
                noisy, target_velocity = flow_match_noisy_input(clean, train_t)
                timesteps = train_t * ti2v_5B.num_train_timesteps
                context = context_from_cache(prompt_cache, prompts, device)

                should_sync = ((step + 1) % args.gradient_accumulation == 0) or (step + 1 == args.steps)
                sync_context = nullcontext()
                if world_size > 1 and not should_sync:
                    sync_context = model.no_sync()

                with sync_context:
                    with torch.amp.autocast("cuda", dtype=param_dtype, enabled=device.type == "cuda"):
                        pred = model(
                            [item for item in noisy],
                            t=timesteps,
                            context=context,
                            seq_len=seq_len,
                        )
                        pred = stack_model_output(pred).float()
                        clean_f = clean.float()
                        if args.prediction_type == "x0":
                            x0_pred = pred
                            loss_main = F.mse_loss(x0_pred, clean_f)
                        else:
                            velocity_pred = pred
                            x0_pred = x0_from_velocity(noisy.float(), velocity_pred, train_t)
                            loss_main = F.mse_loss(velocity_pred, target_velocity.float())

                        loss_x0 = F.mse_loss(x0_pred, clean_f)
                        loss_cos = 1.0 - feature_cosine(x0_pred, clean_f)
                        pred_norm = feature_norm(x0_pred)
                        target_norm = feature_norm(clean_f)
                        loss_norm = (pred_norm - target_norm).abs()
                        loss_temp = temporal_delta_loss(x0_pred, clean_f)
                        total_loss = loss_main
                        if args.prediction_type == "velocity":
                            total_loss = total_loss + args.x0_aux_loss_weight * loss_x0
                        total_loss = total_loss + args.cosine_aux_loss_weight * loss_cos
                        total_loss = total_loss + args.norm_aux_loss_weight * loss_norm
                        total_loss = total_loss + args.temporal_aux_loss_weight * loss_temp
                        loss = total_loss / args.gradient_accumulation
                    loss.backward()

                grad_norm = None
                if should_sync:
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                step += 1
                loss_for_log = reduce_mean(loss_main.detach(), world_size)
                total_loss_for_log = reduce_mean(total_loss.detach(), world_size)
                x0_loss_for_log = reduce_mean(loss_x0.detach(), world_size)
                cos_for_log = reduce_mean(feature_cosine(x0_pred.detach(), clean.float()).detach(), world_size)
                cos_loss_for_log = reduce_mean(loss_cos.detach(), world_size)
                pred_norm_for_log = reduce_mean(pred_norm.detach(), world_size)
                target_norm_for_log = reduce_mean(target_norm.detach(), world_size)
                temp_loss_for_log = reduce_mean(loss_temp.detach(), world_size)
                raw_t_for_log = reduce_mean(raw_t.detach().mean(), world_size)
                train_t_for_log = reduce_mean(train_t.detach().mean(), world_size)
                if is_main:
                    progress.update(1)
                    progress.set_postfix(loss=f"{loss_for_log.item():.4f}")
                    if step % args.log_every == 0 or step == 1:
                        metrics = {
                            "train/loss": float(loss_for_log.item()),
                            "train/loss_total": float(total_loss_for_log.item()),
                            "train/loss_x0": float(x0_loss_for_log.item()),
                            "train/loss_cos": float(cos_loss_for_log.item()),
                            "train/loss_temporal": float(temp_loss_for_log.item()),
                            "train/feature_mse": float(x0_loss_for_log.item()),
                            "train/feature_cosine": float(cos_for_log.item()),
                            "train/pred_feature_norm": float(pred_norm_for_log.item()),
                            "train/target_feature_norm": float(target_norm_for_log.item()),
                            "train/raw_t_mean": float(raw_t_for_log.item()),
                            "train/shifted_t_mean": float(train_t_for_log.item()),
                            "train/effective_dim": effective_dim,
                            "train/lr": float(optimizer.param_groups[0]["lr"]),
                            "train/epoch": epoch,
                            "train/world_size": world_size,
                        }
                        if grad_norm is not None:
                            metrics["train/grad_norm"] = float(grad_norm.detach().cpu())
                        log_swanlab(swanlab_client, metrics, step=step)
                    if step % args.save_every == 0 or step == args.steps:
                        ckpt_path = save_checkpoint(model, optimizer, args, output_dir, step)
                        progress.write(f"saved {ckpt_path}")
                if step >= args.steps:
                    break
            epoch += 1
    finally:
        if is_main:
            progress.close()
            final_path = save_checkpoint(model, optimizer, args, output_dir, step)
            print(f"final checkpoint: {final_path}")
            finish_swanlab(swanlab_client)
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
