from __future__ import annotations

import json

import pandas as pd
import torch
import torch.nn as nn

from wan.features.lerobot import build_lerobot_video_records
from wan.features.lora import LoRAConfig, LoRALinear, inject_lora
from wan.features.modeling import compute_seq_len, flow_match_noisy_input, shifted_timestep
from wan.features.pca import fit_feature_stats, fit_pca, project_feature_to_rgb


def test_compute_seq_len():
    assert compute_seq_len((64, 5, 8, 10), patch_size=(1, 2, 2)) == 5 * 4 * 5


def test_flow_match_noisy_input():
    clean = torch.ones(2, 3, 4, 5, 6)
    noise = torch.zeros_like(clean)
    sigmas = torch.tensor([0.0, 1.0])
    noisy, target = flow_match_noisy_input(clean, sigmas, noise=noise)
    assert torch.allclose(noisy[0], clean[0])
    assert torch.allclose(noisy[1], noise[1])
    assert torch.allclose(target, -torch.ones_like(clean))




def test_shifted_timestep_boundaries_and_direction():
    t = torch.tensor([0.0, 0.25, 0.5, 1.0])
    shifted = shifted_timestep(t, effective_dim=16384, base_dim=4096)
    assert torch.allclose(shifted[0], torch.tensor(0.0))
    assert torch.allclose(shifted[-1], torch.tensor(1.0))
    assert torch.all(shifted >= t)

def test_pca_projection_shape():
    features = [torch.randn(8, 3, 4, 5), torch.randn(8, 3, 4, 5)]
    stats = fit_feature_stats(features)
    normed = [stats.normalize(item) for item in features]
    projector = fit_pca(normed, max_samples=120)
    rgb = project_feature_to_rgb(normed[0], projector)
    assert rgb.shape == (3, 4, 5, 3)
    assert rgb.min() >= 0
    assert rgb.max() <= 1


def test_lora_injection():
    model = nn.Module()
    model.q = nn.Linear(4, 4)
    replaced = inject_lora(model, LoRAConfig(rank=2, alpha=2.0))
    assert replaced == ["q"]
    assert isinstance(model.q, LoRALinear)
    out = model.q(torch.randn(3, 4))
    assert out.shape == (3, 4)



def test_build_lerobot_video_records_v2(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "videos" / "chunk-000" / "video.cam_high").mkdir(parents=True)

    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            }
        ),
        encoding="utf-8",
    )
    (root / "meta" / "modality.json").write_text(
        json.dumps({"video": {"cam_high": {"original_key": "video.cam_high"}}}),
        encoding="utf-8",
    )
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 5}) + "\n",
        encoding="utf-8",
    )
    (root / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 7, "task": "pick the cube"}) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "timestamp": [0.0, 0.1, 0.2, 0.3, 0.4],
            "task_index": [7, 7, 7, 7, 7],
        }
    ).to_parquet(root / "data" / "chunk-000" / "episode_000000.parquet")
    (root / "videos" / "chunk-000" / "video.cam_high" / "episode_000000.mp4").touch()

    records = build_lerobot_video_records(
        root,
        video_keys=["video.cam_high"],
        frame_num=3,
        sample_stride=2,
    )

    assert len(records) == 3
    assert records[0].prompt == "pick the cube"
    assert records[0].video_path.endswith("video.cam_high/episode_000000.mp4")
    assert records[0].timestamps == [0.0, 0.1, 0.2]
    assert records[1].sample_id == "ep000000_step000002_cam_high"



def test_build_lerobot_video_records_uses_fps_without_timestamp(tmp_path):
    root = tmp_path / "dataset_no_timestamp"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "videos" / "chunk-000" / "video.cam_high").mkdir(parents=True)

    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": {
                    "video.cam_high": {
                        "dtype": "video",
                        "info": {"video.fps": 10.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "meta" / "modality.json").write_text(
        json.dumps({"video": {"cam_high": {"original_key": "video.cam_high"}}}),
        encoding="utf-8",
    )
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 4}) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame({"task_index": [0, 0, 0, 0]}).to_parquet(
        root / "data" / "chunk-000" / "episode_000000.parquet"
    )
    (root / "videos" / "chunk-000" / "video.cam_high" / "episode_000000.mp4").touch()

    records = build_lerobot_video_records(
        root,
        video_keys=["cam_high"],
        frame_num=3,
        sample_stride=3,
    )

    assert len(records) == 2
    assert records[0].timestamps == [0.0, 0.1, 0.2]
    assert records[1].timestamps == [0.3, 0.3, 0.3]
