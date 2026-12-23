# ImageNet 256 × 256

Run these commands from the repository root after [installing the ImageNet dependencies](https://github.com/cosmosjhj/R-DiT/tree/main#quick-start).

## Prepare ImageNet

The ImageNet pipeline uses **VA-VAE** (f16d32) and expects `32 × 16 × 16` latents.
The earlier [SD-VAE implementation](https://github.com/cosmosjhj/R-DiT/tree/0e0bed6aefcbbf42a670e83dbb7feb019d206624)
uses `4 × 32 × 32` latents and separate training and sampling scripts.

The examples use eight BF16-capable CUDA GPUs and NCCL. Arrange ImageNet-1K training
images in one folder per class. Allow at least 40 GiB plus filesystem overhead for
about 2.56 million cache files. If you have a compatible cache, set `LATENTS_DIR`
and skip to [training](#train).

```bash
export IMAGENET_TRAIN=/path/to/imagenet/train
python evaluation/download_assets.py --only decoder.pt
torchrun --standalone --nproc-per-node=8 extract_latents.py \
  --data-path "$IMAGENET_TRAIN" --features-path data/latents
```

### Latent cache and reproducibility

The [extractor](../extract_latents.py) center-crops each image, randomly flips it
horizontally and samples a latent with the [pinned encoder](../evaluation/assets.json).
Fresh extractions can differ. The cache contains `latent_metadata.json`,
`imagenet256_features/` and `imagenet256_labels/`.

If `latents_stats.pt` is missing, the launcher estimates channel statistics from
10,000 images using seed 0. Set `LATENT_STATS_PATH` to reuse statistics for the
same absolute cache path.

## Train

```bash
bash launch.sh
```

The [default run](../launch.sh) trains seven blocks for 80,000 updates with adaptive
R4. Setting `R` alone fixes the pass count. These one-layer examples use eight
passes at every step and an adaptive range of four to twelve, respectively.

```bash
L=1 R=8 RESULTS_DIR=runs/l1-r8 bash launch.sh
L=1 R=8 DEPTH_MODE=adaptive DEPTH_SPAN=4 RESULTS_DIR=runs/l1-adaptive-r8 bash launch.sh
```

### Batch size, checkpoints and resuming a run

The default global batch is 1,024 images across eight GPUs, with 32 images per GPU
and four accumulation steps. When changing `CUDA_VISIBLE_DEVICES`, choose a
`MICRO_BATCH_SIZE` so the GPU count times the microbatch size divides 1,024.

Each run saves `config.json` and `throughput.jsonl` under `RESULTS_DIR` (default
`runs/train-80k`). The trainer writes `checkpoints/latest.pt` every 1,000 updates
and a numbered checkpoint every 20,000 updates.

Resume with the same data path, GPU count, batch sizes, L and recursion schedule.
Only load trusted checkpoints. They include optimizer and random number generator state.

```bash
RESUME=runs/train-80k/checkpoints/latest.pt bash launch.sh
```

## Evaluate

Keep the training environment active. The [evaluation script](../evaluate.sh) uses a
separate environment for the TensorFlow metrics.

```bash
python evaluation/download_assets.py
python3.12 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r requirements-eval.txt
bash evaluate.sh
```

By default, evaluation loads the EMA weights from `checkpoints/0080000.pt` and
generates 50,000 images at each classifier-free guidance (CFG) scale of 10, 15
and 20. Allow 9.2 GiB per scale for the sample archive plus space for PNGs.

The checkpoint supplies L and R. Set `RESULTS_DIR` to select a run, `CHECKPOINT_STEP`
to select a checkpoint and `T` to change the number of Euler updates. The default
VA-VAE grid has 50 points, including both endpoints, so `T=49` reproduces it.
Setting `T=50` uses 51 grid points.

```bash
T=25 RESULTS_DIR=runs/l1-r8 bash evaluate.sh
```

Each `evaluation/cfg*/metrics.json` reports FID, sFID, Inception Score, precision
and recall. Setting `T` adds a subdirectory such as `evaluation/t25/`.

## Self-guidance

[Self-guidance](../evaluation/recursion_guidance.py) compares the final two passes at
the same flow time and class label. It reuses the hidden state from one model and
requires at least two passes at each guided step.

```bash
SELF_GUIDANCE=1 RESULTS_DIR=runs/l1-r8 bash evaluate.sh
```

This command uses the one-layer R8 example above. The diamond in [Figure 1(c)](../docs/figure-1.png)
used **adaptive R16 trained for 1M updates**. Those weights are unavailable.

### Guidance settings and controls

The defaults use 99 Euler steps, self-guidance at scale 2 for `0 ≤ t < 0.05`,
and CFG at scale 2 on all 32 channels for `0.11 ≤ t < 1`. Set `SG_SCALE=1` for
the matched CFG-only comparison. Override `SG_START`, `SG_END`, `CFG_SCALE` or `T`
to change the schedule. For your own 1M checkpoint, set `CHECKPOINT_STEP=1000000`
and point `RESULTS_DIR` to its run directory.

## Default model, training and sampling settings

| Setting | ImageNet 256 × 256 |
| --- | --- |
| Denoiser | 186,453,009 parameters, width 1,152, 16 heads |
| Image tokens | 256 tokens on a 16 × 16 grid |
| Optimizer | AdamW, learning rate 0.0002, betas (0.9, 0.95), zero weight decay |
| Sampling | EMA decay 0.9999, Euler timestep shift 0.3 |

The [trainer](../runtime/train_flow.py) draws each image’s flow time independently
from a sigmoid-transformed standard normal. This gives an average of 4.9717 passes
during training. The model sorts the batch by depth, removes each image after
its final pass and restores the original order. Each image keeps the same class
dropout decision across passes. The loss combines velocity MSE and cosine distance.
Gradients flow through every executed pass.

[Default CFG](../evaluation/scheduled_cfg.py) starts at flow time 0.11 and applies to
the first three latent channels. The remaining 29 channels keep their original predictions.
