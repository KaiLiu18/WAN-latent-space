from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from wan.features.io import VideoRecord


LE_ROBOT_MODALITY_FILENAME = "meta/modality.json"
LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT3_TASKS_FILENAME = "meta/tasks.parquet"
LE_ROBOT3_EPISODE_GLOB = "meta/episodes/*/*.parquet"


@dataclass(frozen=True)
class LeRobotVideoKey:
    subkey: str
    logical_key: str
    original_key: str


@dataclass(frozen=True)
class LeRobotEpisode:
    episode_index: int
    length: int
    data_chunk_index: int | None = None
    data_file_index: int | None = None
    videos_from_timestamps: dict[str, float] | None = None
    metadata: dict | None = None


def _stable_hash_int(value: int) -> int:
    digest = hashlib.md5(str(value).encode("utf-8")).hexdigest()
    return int(digest, 16)


def split_trajectory_ids(
    trajectory_ids: Sequence[int],
    mode: Literal["train", "val", "all"],
    val_ratio: float,
) -> list[int]:
    trajectory_ids = sorted(int(item) for item in trajectory_ids)
    if mode == "all" or val_ratio == 0.0:
        return trajectory_ids
    if mode not in {"train", "val"}:
        raise ValueError(f"Unsupported mode: {mode}")

    n_val = max(math.floor(len(trajectory_ids) * val_ratio), 1)
    ids_by_hash = sorted(trajectory_ids, key=lambda item: (_stable_hash_int(item), item))
    val_set = set(ids_by_hash[:n_val])
    if mode == "train":
        return [item for item in trajectory_ids if item not in val_set]
    return [item for item in trajectory_ids if item in val_set]


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def detect_lerobot_version(dataset_root: str | Path) -> str:
    root = Path(dataset_root)
    if (root / LE_ROBOT_EPISODE_FILENAME).exists():
        return "v2.0"
    if list(root.glob(LE_ROBOT3_EPISODE_GLOB)):
        return "v3.0"
    raise FileNotFoundError(
        f"Could not find LeRobot episodes metadata under {root / 'meta'}"
    )


def _normalize_video_subkey(value: str) -> str:
    return value[len("video.") :] if value.startswith("video.") else value


def _load_video_keys(dataset_root: Path, requested: Sequence[str] | None = None) -> list[LeRobotVideoKey]:
    modality_path = dataset_root / LE_ROBOT_MODALITY_FILENAME
    video_meta = {}
    if modality_path.exists():
        modality = _read_json(modality_path)
        video_meta = modality.get("video", {})

    available: dict[str, LeRobotVideoKey] = {}
    for raw_key, meta in video_meta.items():
        subkey = _normalize_video_subkey(raw_key)
        original_key = meta.get("original_key") if isinstance(meta, dict) else None
        original_key = original_key or raw_key
        available[subkey] = LeRobotVideoKey(
            subkey=subkey,
            logical_key=f"video.{subkey}",
            original_key=str(original_key),
        )

    if not available:
        for path in sorted(dataset_root.glob("videos/chunk-*/*/episode_*.mp4")):
            original_key = path.parent.name
            subkey = _normalize_video_subkey(original_key)
            available[subkey] = LeRobotVideoKey(
                subkey=subkey,
                logical_key=f"video.{subkey}",
                original_key=original_key,
            )

    if requested:
        selected = []
        for key in requested:
            subkey = _normalize_video_subkey(key)
            if subkey not in available:
                raise KeyError(
                    f"Video key {key!r} was not found. Available keys: {sorted(available)}"
                )
            selected.append(available[subkey])
        return selected

    return [available[key] for key in sorted(available)]


def _task_text_from_row(row: pd.Series | dict) -> str | None:
    for key in ("task", "task_description", "instruction", "language_instruction"):
        if key in row and row[key] is not None:
            return str(row[key])
    return None


def _load_tasks(dataset_root: Path, version: str) -> dict[int, str]:
    tasks: dict[int, str] = {}
    if version == "v2.0":
        path = dataset_root / LE_ROBOT_TASKS_FILENAME
        if not path.exists():
            return tasks
        for item in _read_jsonl(path):
            task_index = item.get("task_index", item.get("index"))
            text = _task_text_from_row(item)
            if task_index is not None and text is not None:
                tasks[int(task_index)] = text
        return tasks

    path = dataset_root / LE_ROBOT3_TASKS_FILENAME
    if not path.exists():
        return tasks
    frame = pd.read_parquet(path)
    for _, row in frame.iterrows():
        task_index = row.get("task_index", row.get("index"))
        text = _task_text_from_row(row)
        if task_index is not None and text is not None:
            tasks[int(task_index)] = text
    return tasks


def _load_episodes(dataset_root: Path, version: str) -> list[LeRobotEpisode]:
    if version == "v2.0":
        episodes = []
        for item in _read_jsonl(dataset_root / LE_ROBOT_EPISODE_FILENAME):
            episodes.append(
                LeRobotEpisode(
                    episode_index=int(item["episode_index"]),
                    length=int(item["length"]),
                    metadata=item,
                )
            )
        return episodes

    episodes = []
    for path in sorted(dataset_root.glob(LE_ROBOT3_EPISODE_GLOB)):
        frame = pd.read_parquet(path)
        for _, row in frame.iterrows():
            from_timestamps = {}
            for column in frame.columns:
                if column.startswith("videos/") and column.endswith("/from_timestamp"):
                    video_key = column[len("videos/") : -len("/from_timestamp")]
                    from_timestamps[video_key] = float(row[column])
            episodes.append(
                LeRobotEpisode(
                    episode_index=int(row["episode_index"]),
                    length=int(row["length"]),
                    data_chunk_index=int(row["data/chunk_index"]),
                    data_file_index=int(row["data/file_index"]),
                    videos_from_timestamps=from_timestamps,
                    metadata=row.to_dict(),
                )
            )
    return episodes


def _format_episode_path(
    dataset_root: Path,
    pattern: str,
    episode: LeRobotEpisode,
    chunks_size: int,
    version: str,
    video_key: LeRobotVideoKey | None = None,
) -> Path:
    kwargs = {
        "episode_chunk": int(episode.episode_index) // int(chunks_size),
        "episode_index": int(episode.episode_index),
    }
    if version == "v3.0":
        kwargs.update(
            {
                "chunk_index": episode.data_chunk_index,
                "file_index": episode.data_file_index,
            }
        )
    if video_key is not None:
        kwargs["video_key"] = video_key.original_key
    return dataset_root / pattern.format(**kwargs)


def _video_key_candidates(video_key: LeRobotVideoKey) -> tuple[str, ...]:
    return (
        video_key.original_key,
        video_key.logical_key,
        video_key.subkey,
        _normalize_video_subkey(video_key.original_key),
    )


def _video_timestamp_offset(episode: LeRobotEpisode, video_key: LeRobotVideoKey) -> float:
    offsets = episode.videos_from_timestamps or {}
    for key in _video_key_candidates(video_key):
        if key in offsets:
            return float(offsets[key])
    return 0.0


def _video_fps(info_meta: dict, video_key: LeRobotVideoKey) -> float | None:
    features = info_meta.get("features", {})
    for key in _video_key_candidates(video_key):
        feature_meta = features.get(key)
        if not isinstance(feature_meta, dict):
            continue
        info = feature_meta.get("info", feature_meta)
        for fps_key in ("video.fps", "fps"):
            if fps_key in info and info[fps_key]:
                return float(info[fps_key])
    return None


def _load_episode_table(
    dataset_root: Path,
    info_meta: dict,
    episode: LeRobotEpisode,
    version: str,
) -> pd.DataFrame:
    chunks_size = int(info_meta["chunks_size"])
    data_path = _format_episode_path(
        dataset_root,
        info_meta["data_path"],
        episode,
        chunks_size,
        version,
    )
    if not data_path.exists():
        raise FileNotFoundError(f"Parquet file not found at {data_path}")

    data = pd.read_parquet(data_path)
    if version == "v3.0" and "episode_index" in data.columns:
        data = data.loc[data["episode_index"] == episode.episode_index].copy()
    return data


def _prompt_for_sample(
    data: pd.DataFrame,
    episode: LeRobotEpisode,
    tasks: dict[int, str],
    prompt_key: str | None,
    default_prompt: str,
) -> str:
    if prompt_key and prompt_key in data.columns and len(data):
        value = data[prompt_key].iloc[0]
        if value is not None:
            return str(value)

    if "task_index" in data.columns and len(data):
        task_index = int(data["task_index"].iloc[0])
        if task_index in tasks:
            return tasks[task_index]

    metadata = episode.metadata or {}
    task_index = metadata.get("task_index")
    if task_index is not None and int(task_index) in tasks:
        return tasks[int(task_index)]

    text = _task_text_from_row(metadata)
    if text is not None:
        return text
    return default_prompt


def build_lerobot_video_records(
    dataset_root: str | Path,
    video_keys: Sequence[str] | None = None,
    frame_num: int = 121,
    frame_stride: int = 1,
    sample_stride: int | None = None,
    mode: Literal["train", "val", "all"] = "train",
    val_ratio: float = 0.0,
    prompt_key: str | None = None,
    default_prompt: str = "",
    max_samples: int | None = None,
    require_videos: bool = True,
) -> list[VideoRecord]:
    """Build Wan feature-space records from a LeRobot v2/v3 dataset.

    The path, split, timestamp, and video-key handling mirrors the LDA
    LeRobot reader, while intentionally ignoring action/state modalities.
    """

    if frame_num <= 0:
        raise ValueError("frame_num must be positive")
    if frame_stride <= 0:
        raise ValueError("frame_stride must be positive")
    if sample_stride is None:
        sample_stride = frame_num * frame_stride
    if sample_stride <= 0:
        raise ValueError("sample_stride must be positive")

    root = Path(dataset_root)
    info_meta = _read_json(root / LE_ROBOT_INFO_FILENAME)
    version = detect_lerobot_version(root)
    chunks_size = int(info_meta["chunks_size"])
    selected_video_keys = _load_video_keys(root, video_keys)
    tasks = _load_tasks(root, version)
    episodes = _load_episodes(root, version)
    episode_ids = set(split_trajectory_ids([item.episode_index for item in episodes], mode, val_ratio))

    records: list[VideoRecord] = []
    for episode in sorted(episodes, key=lambda item: item.episode_index):
        if episode.episode_index not in episode_ids:
            continue
        data = _load_episode_table(root, info_meta, episode, version)
        has_timestamps = "timestamp" in data.columns
        timestamps = data["timestamp"].to_numpy(dtype=np.float64) if has_timestamps else None
        trajectory_length = len(timestamps) if has_timestamps else max(int(episode.length), len(data))
        if trajectory_length == 0:
            continue

        prompt = _prompt_for_sample(data, episode, tasks, prompt_key, default_prompt)
        starts = range(0, trajectory_length, sample_stride)
        for base_index in starts:
            indices = base_index + np.arange(frame_num, dtype=np.int64) * frame_stride
            indices = np.clip(indices, 0, trajectory_length - 1)
            for video_key in selected_video_keys:
                if has_timestamps:
                    clip_timestamps = timestamps[indices]
                else:
                    fps = _video_fps(info_meta, video_key)
                    if fps is None or fps <= 0:
                        raise ValueError(
                            "LeRobot parquet has no timestamp column and video fps "
                            f"metadata is unavailable for {video_key.logical_key}"
                        )
                    clip_timestamps = indices.astype(np.float64) / fps
                video_path = _format_episode_path(
                    root,
                    info_meta["video_path"],
                    episode,
                    chunks_size,
                    version,
                    video_key=video_key,
                )
                if version == "v3.0" and episode.videos_from_timestamps:
                    clip_timestamps = clip_timestamps + _video_timestamp_offset(episode, video_key)
                if require_videos and not video_path.exists():
                    raise FileNotFoundError(f"Video file not found at {video_path}")
                sample_id = (
                    f"ep{episode.episode_index:06d}_step{base_index:06d}_"
                    f"{video_key.subkey.replace('/', '_')}"
                )
                records.append(
                    VideoRecord(
                        video_path=str(video_path),
                        prompt=prompt,
                        sample_id=sample_id,
                        timestamps=[float(item) for item in clip_timestamps],
                        video_key=video_key.logical_key,
                        episode_index=episode.episode_index,
                        base_index=base_index,
                    )
                )
                if max_samples is not None and len(records) >= max_samples:
                    return records
    return records
