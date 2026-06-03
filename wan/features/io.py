from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

import torch
import torch.nn.functional as F


@dataclass
class VideoRecord:
    video_path: str
    prompt: str = ""
    sample_id: str | None = None
    feature_path: str | None = None
    timestamps: list[float] | None = None
    video_key: str | None = None
    episode_index: int | None = None
    base_index: int | None = None

    @classmethod
    def from_mapping(cls, item: dict) -> "VideoRecord":
        video_path = item.get("video_path") or item.get("video") or item.get("path")
        if not video_path:
            raise ValueError(f"manifest item is missing video_path: {item}")
        timestamps = item.get("timestamps")
        if isinstance(timestamps, str) and timestamps:
            try:
                timestamps = json.loads(timestamps)
            except json.JSONDecodeError:
                timestamps = [float(value) for value in timestamps.split(",") if value]

        return cls(
            video_path=str(video_path),
            prompt=str(item.get("prompt", "")),
            sample_id=item.get("sample_id") or item.get("id"),
            feature_path=item.get("feature_path"),
            timestamps=timestamps,
            video_key=item.get("video_key"),
            episode_index=item.get("episode_index"),
            base_index=item.get("base_index"),
        )


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_manifest(path: str | Path) -> list[VideoRecord]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return [VideoRecord.from_mapping(row) for row in csv.DictReader(f)]

    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(VideoRecord.from_mapping(json.loads(line)))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}") from exc
    return records


def write_manifest(records: Iterable[VideoRecord], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def stable_sample_id(record: VideoRecord, index: int) -> str:
    if record.sample_id:
        return str(record.sample_id)
    stem = Path(record.video_path).stem
    return f"{index:06d}_{stem}"


def feature_path_for(
    record: VideoRecord,
    output_dir: str | Path,
    index: int,
    suffix: str = ".pt",
) -> Path:
    return Path(output_dir) / f"{stable_sample_id(record, index)}{suffix}"


def load_video_frames(
    path: str | Path,
    num_frames: int | None = None,
    size: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.float32,
    timestamps: Iterable[float] | None = None,
    video_backend: str = "auto",
    pad_to_multiple: int | None = None,
) -> torch.Tensor:
    """Load a video as [T, C, H, W] float tensor in [0, 1]."""

    timestamp_values = None if timestamps is None else list(timestamps)

    def sample_indices(total_frames: int, fps: float | None = None) -> list[int]:
        if total_frames <= 0:
            return []
        if timestamp_values is not None:
            if fps is not None and fps > 0:
                indices = [int(round(ts * fps)) for ts in timestamp_values]
            else:
                indices = [int(round(ts)) for ts in timestamp_values]
        elif num_frames is not None:
            indices = torch.linspace(0, total_frames - 1, num_frames).round().long().tolist()
        else:
            indices = list(range(total_frames))
        return [min(max(int(idx), 0), total_frames - 1) for idx in indices]

    def load_decord() -> torch.Tensor:
        import decord

        reader = decord.VideoReader(str(path))
        total_frames = len(reader)
        if timestamp_values is not None:
            frame_ts = reader.get_frame_timestamp(range(total_frames))
            ts = torch.tensor(timestamp_values, dtype=torch.float64)
            frame_starts = torch.as_tensor(frame_ts[:, 0], dtype=torch.float64)
            indices = torch.argmin(torch.abs(frame_starts[:, None] - ts[None, :]), dim=0)
            indices = indices.to(dtype=torch.long).tolist()
        else:
            indices = sample_indices(total_frames)
        if not indices:
            raise ValueError(f"video has no decodable frames: {path}")
        frames = reader.get_batch(indices).asnumpy()
        return torch.from_numpy(frames).permute(0, 3, 1, 2)

    def load_torchcodec() -> torch.Tensor:
        from torchcodec.decoders import VideoDecoder

        decoder = VideoDecoder(str(path), dimension_order="NHWC", device="cpu")
        if timestamp_values is not None:
            if not timestamp_values:
                raise ValueError(f"video has no requested timestamps: {path}")
            frames = decoder.get_frames_played_at([float(ts) for ts in timestamp_values]).data
        else:
            total_frames = len(decoder)
            indices = sample_indices(total_frames)
            if not indices:
                raise ValueError(f"video has no decodable frames: {path}")
            frames = decoder.get_frames_at(indices).data
        return frames.permute(0, 3, 1, 2)

    def load_opencv() -> torch.Tensor:
        import cv2

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"unable to open video: {path}")
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = []
            for idx in sample_indices(total_frames, fps=fps):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"unable to read frame {idx} from {path}")
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(torch.from_numpy(frame).permute(2, 0, 1))
        finally:
            cap.release()
        if not frames:
            raise ValueError(f"video has no decodable frames: {path}")
        return torch.stack(frames)

    def load_imageio() -> torch.Tensor:
        import imageio.v2 as imageio

        reader = imageio.get_reader(str(path))
        try:
            meta = reader.get_meta_data()
            all_frames = [torch.from_numpy(frame).permute(2, 0, 1) for frame in reader]
        finally:
            reader.close()
        if not all_frames:
            raise ValueError(f"video has no decodable frames: {path}")
        fps = float(meta.get("fps") or 0.0)
        indices = sample_indices(len(all_frames), fps=fps if timestamp_values is not None else None)
        return torch.stack([all_frames[idx] for idx in indices])

    loaders = {
        "torchcodec": load_torchcodec,
        "decord": load_decord,
        "opencv": load_opencv,
        "imageio": load_imageio,
    }
    if video_backend == "auto":
        backend_order = ("torchcodec", "decord", "opencv", "imageio")
    else:
        if video_backend not in loaders:
            raise ValueError(f"unknown video backend: {video_backend}")
        backend_order = (video_backend,)

    errors = []
    video = None
    for backend in backend_order:
        try:
            video = loaders[backend]()
            break
        except Exception as exc:
            errors.append(f"{backend}: {exc}")
    if video is None:
        raise RuntimeError(f"failed to load video {path}: {'; '.join(errors)}")

    if video.numel() == 0:
        raise ValueError(f"video has no decodable frames: {path}")

    video = video.to(dtype=torch.float32).div_(255.0)
    if num_frames is not None and video.shape[0] != num_frames:
        idx = torch.linspace(0, video.shape[0] - 1, num_frames).round().long()
        video = video[idx]
    if size is not None:
        video = F.interpolate(video, size=size, mode="bilinear", align_corners=False)
    if pad_to_multiple is not None and pad_to_multiple > 1:
        height, width = video.shape[-2:]
        pad_h = (-height) % pad_to_multiple
        pad_w = (-width) % pad_to_multiple
        if pad_h or pad_w:
            video = F.pad(video, (0, pad_w, 0, pad_h), mode="replicate")
    return video.to(dtype=dtype)


def _safetensors_metadata(metadata: dict | None) -> dict[str, str]:
    result = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        if isinstance(value, str):
            result[key] = value
        elif isinstance(value, (int, float, bool)):
            result[key] = str(value)
        else:
            result[key] = json.dumps(value, ensure_ascii=False)
    return result


def save_tensor(tensor: torch.Tensor, path: str | Path, metadata: dict | None = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    payload = {"tensor": tensor.detach().cpu(), "metadata": metadata or {}}
    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import save_file
        except ImportError as exc:
            raise RuntimeError("safetensors is required for .safetensors output") from exc
        save_file(
            {"tensor": payload["tensor"]},
            str(path),
            metadata=_safetensors_metadata(payload["metadata"]),
        )
    else:
        torch.save(payload, path)


def load_tensor(path: str | Path, map_location: str | torch.device = "cpu") -> torch.Tensor:
    path = Path(path)
    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError("safetensors is required for .safetensors input") from exc
        return load_file(str(path), device=str(map_location))["tensor"]

    payload = torch.load(path, map_location=map_location)
    if isinstance(payload, dict) and "tensor" in payload:
        return payload["tensor"]
    if isinstance(payload, torch.Tensor):
        return payload
    raise ValueError(f"unsupported tensor payload in {path}")


def iter_feature_tensors(
    manifest: Iterable[VideoRecord],
    map_location: str | torch.device = "cpu",
) -> Iterator[torch.Tensor]:
    for record in manifest:
        if not record.feature_path:
            raise ValueError(f"record has no feature_path: {record}")
        yield load_tensor(record.feature_path, map_location=map_location)
