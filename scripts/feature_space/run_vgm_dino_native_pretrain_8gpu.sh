#!/usr/bin/env bash
set -euo pipefail

eval "$(/mnt/home/miniconda3/bin/conda shell.bash hook)"
conda activate /mnt/home/miniconda3/envs/LDA

export PYTHONPATH=/mnt/home/code/Wan2.2:${PYTHONPATH:-}
export TORCH_HOME=${TORCH_HOME:-/mnt/home/.cache/torch}
export PYTORCH_KERNEL_CACHE_PATH=${PYTORCH_KERNEL_CACHE_PATH:-/mnt/home/.cache/torch/kernels}
export TORCHINDUCTOR_MAX_AUTOTUNE_PRUNE_CHOICES_BASED_ON_SHARED_MEM=1
export TORCHINDUCTOR_MAX_AUTOTUNE_REPORT_CHOICES_STATS=0
export NCCL_IB_TIMEOUT=31
export NCCL_IB_RETRY_CNT=7
export NCCL_IB_AR_THRESHOLD=0
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export WANDB_MODE=${WANDB_MODE:-online}

LDA_SWANLAB_SCRIPT=/mnt/home/liukai/code/LDA/scripts/run_scripts/Robocasa/run_lerobot_datasets_LDA.sh
if [[ -z "${SWANLAB_API_KEY:-}" && -f "${LDA_SWANLAB_SCRIPT}" ]]; then
  SWANLAB_API_KEY_FROM_LDA=$(awk -F= '/^export SWANLAB_API_KEY=/ {print $2; exit}' "${LDA_SWANLAB_SCRIPT}" || true)
  if [[ -n "${SWANLAB_API_KEY_FROM_LDA}" ]]; then
    export SWANLAB_API_KEY="${SWANLAB_API_KEY_FROM_LDA}"
  fi
fi

SOURCE_MANIFEST=${SOURCE_MANIFEST:-/mnt/home/dino_features_galbot_beat_block_front_head_left/manifest_front_head_left.jsonl}
FEATURE_ROOT=${FEATURE_ROOT:-/mnt/project/world_model/checkpoints/lda_v2/VGM/dino_features_galbot_beat_block_front_head_left_native_49f}
PRETRAIN_DIR=${PRETRAIN_DIR:-/mnt/project/world_model/starVLA_storage/diffsynth_models/Wan-AI/Wan2.2-TI2V-5B}
TEXT_CHECKPOINT_DIR=${TEXT_CHECKPOINT_DIR:-/mnt/project/world_model/starVLA_storage/diffsynth_models/Wan-AI/Wan2.1-I2V-14B-480P}
RUN_ROOT=${RUN_ROOT:-/mnt/project/world_model/checkpoints/lda_v2/VGM}
RUN_ID=${RUN_ID:-wan_ti2v5b_dino_native_beat_block_front_head_left_49f}
OUT_DIR=${RUN_ROOT}/${RUN_ID}
mkdir -p "${FEATURE_ROOT}" "${OUT_DIR}"
cp "$0" "${OUT_DIR}/"

NPROC_PER_NODE=${NPROC_PER_NODE:-8}
STEPS=${STEPS:-5000}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACC=${GRAD_ACC:-4}
SAVE_EVERY=${SAVE_EVERY:-500}
LOG_EVERY=${LOG_EVERY:-10}
LR=${LR:-1e-4}
NUM_WORKERS=${NUM_WORKERS:-2}
TRAIN_MODE=${TRAIN_MODE:-head_lora}
LORA_RANK=${LORA_RANK:-8}
LORA_ALPHA=${LORA_ALPHA:-8.0}
FEATURE_PATCH_SIZE=${FEATURE_PATCH_SIZE:-1,4,4}
PAD_TO_MULTIPLE=${PAD_TO_MULTIPLE:-56}

python - <<'PY'
from pathlib import Path
required = [
    Path('/mnt/home/.cache/torch/hub/facebookresearch_dinov2_main/hubconf.py'),
    Path('/mnt/home/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth'),
    Path('/mnt/home/dino_features_galbot_beat_block_front_head_left/manifest_front_head_left.jsonl'),
    Path('/mnt/project/world_model/starVLA_storage/diffsynth_models/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-00001-of-00003.safetensors'),
    Path('/mnt/project/world_model/starVLA_storage/diffsynth_models/Wan-AI/Wan2.1-I2V-14B-480P/models_t5_umt5-xxl-enc-bf16.pth'),
    Path('/mnt/project/world_model/starVLA_storage/diffsynth_models/Wan-AI/Wan2.1-I2V-14B-480P/google/umt5-xxl'),
]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise SystemExit('missing required paths:\n' + '\n'.join(missing))
PY

if [[ ! -f "${FEATURE_ROOT}/features_manifest.jsonl" ]]; then
  echo "[INFO] extracting native DINO features without image/feature resize into ${FEATURE_ROOT}"
  python /mnt/home/code/Wan2.2/scripts/feature_space/prepare_features.py \
    --manifest "${SOURCE_MANIFEST}" \
    --output-dir "${FEATURE_ROOT}" \
    --extractor dino \
    --model-name dinov2_vitb14 \
    --device cuda \
    --frame-num 49 \
    --video-size none \
    --input-size none \
    --pad-to-multiple "${PAD_TO_MULTIPLE}" \
    --batch-size 8 \
    --video-backend torchcodec \
    --skip-existing
fi

torchrun \
  --standalone \
  --nnodes 1 \
  --nproc_per_node "${NPROC_PER_NODE}" \
  /mnt/home/code/Wan2.2/scripts/feature_space/train_feature_wan.py \
  --features-manifest "${FEATURE_ROOT}/features_manifest.jsonl" \
  --checkpoint-dir "${PRETRAIN_DIR}" \
  --text-checkpoint-dir "${TEXT_CHECKPOINT_DIR}" \
  --output-dir "${OUT_DIR}" \
  --stats "${FEATURE_ROOT}/feature_stats.pt" \
  --dtype bf16 \
  --steps "${STEPS}" \
  --batch-size "${BATCH_SIZE}" \
  --gradient-accumulation "${GRAD_ACC}" \
  --lr "${LR}" \
  --num-workers "${NUM_WORKERS}" \
  --save-every "${SAVE_EVERY}" \
  --log-every "${LOG_EVERY}" \
  --train-mode "${TRAIN_MODE}" \
  --lora-rank "${LORA_RANK}" \
  --lora-alpha "${LORA_ALPHA}" \
  --feature-patch-size "${FEATURE_PATCH_SIZE}" \
  --swanlab-project WAN-dino-space \
  --swanlab-workspace Onway \
  --swanlab-run-name "${RUN_ID}" \
  --swanlab-mode cloud \
  2>&1 | tee "${OUT_DIR}/train.log"
