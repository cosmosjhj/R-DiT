#!/usr/bin/env bash
# Evaluate ImageNet EMA weights and preserve samples and metrics for each setting.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
assets="${ASSETS:-$root/assets}"
config="${CONFIG:-vavae}"
case "$config" in
  vavae)
    train="${RESULTS_DIR:-$root/runs/train-80k}"
    decoder=("$assets/decoder.pt")
    options=(--decoder "$assets/decoder.pt")
    [[ -z "${SAMPLER:-}" ]] || { echo "VA-VAE uses Euler sampling" >&2; exit 1; }
    ;;
  sdvae)
    train="${RESULTS_DIR:-$root/runs/sdvae}"
    decoder=()
    sampler="${SAMPLER:-ddim}"
    [[ "$sampler" == ddim || "$sampler" == ddpm ]] || { echo "Choose SAMPLER=ddim or ddpm" >&2; exit 1; }
    [[ "${SELF_GUIDANCE:-0}" == 0 ]] || { echo "Self-guidance requires CONFIG=vavae" >&2; exit 1; }
    options=(--sampler "$sampler")
    ;;
  *) echo "Choose CONFIG=vavae or CONFIG=sdvae" >&2; exit 1 ;;
esac
step="${CHECKPOINT_STEP:-80000}"
[[ "$step" =~ ^[1-9][0-9]*$ ]] || { echo "CHECKPOINT_STEP must be a positive integer" >&2; exit 1; }
printf -v checkpoint '%s/checkpoints/%07d.pt' "$train" "$step"
eval_python="${EVAL_PYTHON:-$root/.venv-eval/bin/python}"
run() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}
base="$train/evaluation"
[[ "$step" == 80000 ]] || base="$base/step$step"
steps=(--steps 50)
scales=(10 15 20)
guidance=()
if [[ "$config" == sdvae ]]; then
  T="${T:-250}"
  scales=(0)
  base="$base/$sampler"
fi
if [[ "${SELF_GUIDANCE:-0}" == 1 ]]; then
  scale="${SG_SCALE:-2}"
  start="${SG_START:-0}"
  end="${SG_END:-0.05}"
  guidance=(--self-guidance --sg-scale "$scale" --sg-start "$start" --sg-end "$end")
  scales=(2)
  T="${T:-99}"
  base="$base/sg${scale}_${start}-${end}"
elif [[ "${SELF_GUIDANCE:-0}" != 0 || -n "${SG_SCALE:-}${SG_START:-}${SG_END:-}" ]]; then
  echo "Set SELF_GUIDANCE=1 to use self-guidance options" >&2
  exit 1
fi
[[ -z "${CFG_SCALE:-}" ]] || scales=("$CFG_SCALE")
if [[ -n "${T:-}" ]]; then
  [[ "$T" =~ ^[1-9][0-9]*$ ]] || { echo "T must be a positive integer" >&2; exit 1; }
  if [[ "$config" == sdvae && "$T" -gt 1000 ]]; then
    echo "SD-VAE supports at most 1000 steps" >&2; exit 1
  fi
  steps=(--T "$T")
  base="$base/t$T"
fi
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  for file in "$checkpoint" "${decoder[@]}" "$assets/inception.pb" "$assets/reference.npz" "$eval_python"; do
    [[ -f "$file" ]] || { echo "Missing $file" >&2; exit 1; }
  done
fi
for cfg in "${scales[@]}"; do
  out="$base/cfg$cfg"
  run "${RDIT_PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="${#gpus[@]}" \
    "$root/evaluation/sample.py" --checkpoint "$checkpoint" --config "$config" "${options[@]}" \
    --output "$out" "${steps[@]}" --cfg-scale "$cfg" --num-samples 50000 --batch-size 4 \
    --expected-checkpoint-step "$step" "${guidance[@]}"
  run "$eval_python" "$root/evaluation/metrics.py" --samples "$out/samples-50000.npz" \
    --reference "$assets/reference.npz" --inception "$assets/inception.pb" \
    --expected-samples 50000 --output "$out/metrics.json"
done
