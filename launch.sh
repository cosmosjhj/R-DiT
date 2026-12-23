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
config="${CONFIG:-vavae}"
capacity="${MAX_RECURSION_STEPS:-0}"
case "$config" in
  vavae)
    DATA="${LATENTS_DIR:-${VAVAE_DATA_PATH:-$ROOT/data/latents}}"
    STATS="${LATENT_STATS_PATH:-${VAVAE_STATS_PATH:-$DATA/latents_stats.pt}}"
    run="$ROOT/runs/train-80k"
    layers=7
    batch=1024
    options=(--stats "$STATS" --recursion-sampling-points 50)
    if [[ -z "${R:-}${DEPTH_MODE:-}${DEPTH_SPAN:-}${MAX_RECURSION_STEPS:-}" ]]; then
      capacity=6
    fi
    ;;
  sdvae)
    DATA="${LATENTS_DIR:-$ROOT/data/sdvae}"
    run="$ROOT/runs/sdvae"
    layers=3
    batch=256
    options=()
    R="${R:-4}"
    ;;
  *) echo "Choose CONFIG=vavae or CONFIG=sdvae" >&2; exit 1 ;;
esac
CMD=("$PYTHON" -m torch.distributed.run --nproc_per_node="${#GPUS[@]}" --master_port="${MASTER_PORT:-29689}"
 "$ROOT/runtime/train.py" --config "$config" --data "$DATA" "${options[@]}"
 --output "${RESULTS_DIR:-$run}"
 --L "${L:-$layers}" --max-recursion-steps "$capacity"
 --gradient-as-bucket-view
 --max-steps "${MAX_STEPS:-80000}" --global-batch "${GLOBAL_BATCH_SIZE:-$batch}"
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
 if [[ "$config" == vavae ]]; then
   "$PYTHON" "$ROOT/runtime/latent_data.py" "$DATA" "$STATS"
 fi
 exec "${CMD[@]}"
fi
