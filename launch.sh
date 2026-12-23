#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TMPDIR="$ROOT/.cache/rdit/tmp"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/.cache/rdit/inductor"
export TRITON_CACHE_DIR="$ROOT/.cache/rdit/triton"

PYTHON="${RDIT_PYTHON:-python}"
DATA="${LATENTS_DIR:-${VAVAE_DATA_PATH:-$ROOT/data/latents}}"
STATS="${LATENT_STATS_PATH:-${VAVAE_STATS_PATH:-$DATA/latents_stats.pt}}"

# With no overrides, preserve the released adaptive R4 command.
capacity="${MAX_RECURSION_STEPS:-0}"
if [[ -z "${R:-}${DEPTH_MODE:-}${DEPTH_SPAN:-}${MAX_RECURSION_STEPS:-}" ]]; then
  capacity=6
fi
CMD=("$PYTHON" -m torch.distributed.run --nproc_per_node="${#GPUS[@]}" --master_port="${MASTER_PORT:-29689}"
 "$ROOT/runtime/train_flow.py" --data "$DATA" --stats "$STATS"
 --output "${RESULTS_DIR:-$ROOT/runs/train-80k}"
 --recursion-sampling-points 50
 --L "${L:-7}" --max-recursion-steps "$capacity"
 --qk-norm --no-activation-checkpoint --gradient-as-bucket-view
 --max-steps "${MAX_STEPS:-80000}" --global-batch "${GLOBAL_BATCH_SIZE:-1024}"
 --micro-batch "${MICRO_BATCH_SIZE:-32}" --workers "${NUM_WORKERS:-8}"
 --log-every "${LOG_EVERY:-100}" --ckpt-every "${CKPT_EVERY:-20000}"
 --recovery-every "${RECOVERY_EVERY:-1000}"
 --stop-after "${BENCHMARK_STEPS:-0}")
[[ -z "${R:-}" ]] || CMD+=(--R "$R")
[[ -z "${DEPTH_MODE:-}" ]] || CMD+=(--depth-mode "$DEPTH_MODE")
[[ -z "${DEPTH_SPAN:-}" ]] || CMD+=(--depth-span "$DEPTH_SPAN")
[[ -z "${RESUME:-}" ]] || CMD+=(--resume "$RESUME")
[[ "${SAVE_FINAL:-0}" != 1 ]] || CMD+=(--save-final)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
 printf '%q ' "${CMD[@]}"; printf '\n'
else
 mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
 "$PYTHON" "$ROOT/runtime/latent_data.py" "$DATA" "$STATS"
 exec "${CMD[@]}"
fi
