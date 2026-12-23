# ImageNet 256 × 256

Run these commands from the repository root after [installing the ImageNet dependencies](https://github.com/cosmosjhj/R-DiT/tree/main#quick-start).

## Prepare ImageNet

Choose the autoencoder before extraction. Each recipe has its own cache and run
directory. The examples use eight BF16-capable CUDA GPUs and NCCL.

| Setting | [VA-VAE](../configs/vavae.yaml) | [SD-VAE](../configs/sdvae.yaml) |
| --- | --- | --- |
| Latents | 32 × 16 × 16 | 4 × 32 × 32 |
| Patch size | 1 × 1 | 2 × 2 |
| Cache | `data/latents` | `data/sdvae` |
| Run | `runs/train-80k` | `runs/sdvae` |
| Global batch | 1,024 | 256 |
| Raw feature storage | 40 GiB | 20 GiB |

Arrange ImageNet-1K training images in one folder per class. Allow extra space for
about 2.56 million files per cache. Use an empty output directory for each extraction.
If you already have a compatible cache, set `LATENTS_DIR` and skip to [training](#train).

```bash
export IMAGENET_TRAIN=/path/to/imagenet/train
```

### VA-VAE

```bash
python evaluation/download_assets.py --only decoder.pt
python -m torch.distributed.run --standalone --nproc-per-node=8 extract_latents.py --config vavae \
  --data-path "$IMAGENET_TRAIN" --features-path data/latents
```

The launcher estimates per-channel statistics from 10,000 images using seed 0
when `latents_stats.pt` is missing. Set `LATENT_STATS_PATH` to reuse statistics
for the same absolute cache path.

### SD-VAE

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 extract_latents.py --config sdvae \
  --data-path "$IMAGENET_TRAIN" --features-path data/sdvae
```

The first run downloads the [frozen SD-VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a)
through Diffusers. The extractor multiplies each latent by `0.18215` once. Sampling
reverses this scaling before decoding. SD-VAE skips channel normalization.

Both [extraction paths](../extract_latents.py) center-crop each image, randomly
flip it horizontally and sample one latent. A cache contains `latent_metadata.json`,
`imagenet256_features/` and `imagenet256_labels/`. Re-extract older caches that
lack encoder metadata.

## Train

Choose one run below. VA-VAE is the default. Set `L` for the number of shared
blocks and `R` for a fixed pass count. Adaptive mode varies the pass count around R.

```bash
CONFIG=vavae bash launch.sh
CONFIG=sdvae L=3 R=4 bash launch.sh
```

These one-layer VA-VAE examples use eight fixed passes and an adaptive range of
four to twelve, respectively. Give each experiment its own `RESULTS_DIR`.

```bash
L=1 R=8 RESULTS_DIR=runs/l1-r8 bash launch.sh
L=1 R=8 DEPTH_MODE=adaptive DEPTH_SPAN=4 RESULTS_DIR=runs/l1-adaptive-r8 bash launch.sh
```

### Batch size, checkpoints and resuming a run

The [launcher](../launch.sh) defaults to 80,000 updates with 32 images per GPU.
When changing `CUDA_VISIBLE_DEVICES`, choose a `MICRO_BATCH_SIZE` so the GPU count
times the microbatch size divides the global batch.

The trainer writes `checkpoints/latest.pt` every 1,000 updates and a numbered
checkpoint every 20,000 updates. Resume with the same recipe, data path, GPU count,
batch sizes, L and recursion schedule. Only load trusted checkpoints.

```bash
RESUME=runs/train-80k/checkpoints/latest.pt bash launch.sh
CONFIG=sdvae RESUME=runs/sdvae/checkpoints/latest.pt bash launch.sh
```

## Evaluate

Keep the training environment active. The [evaluation script](../evaluate.sh) uses a
separate environment for TensorFlow metrics. Both recipes use the same reference
statistics and Inception weights.

```bash
python evaluation/download_assets.py --only reference.npz inception.pb
python3.12 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r requirements-eval.txt
```

VA-VAE also needs `assets/decoder.pt` from [extraction](#va-vae). Evaluation
sweeps classifier-free guidance (CFG) scales 10, 15 and 20 by default.

For VA-VAE, `T` counts Euler updates. The default grid has 50 points, including
both endpoints, so `T=49` reproduces it. Setting `T=50` uses 51 grid points.

```bash
CONFIG=vavae bash evaluate.sh
T=25 RESULTS_DIR=runs/l1-r8 bash evaluate.sh
```

SD-VAE uses deterministic DDIM with 250 steps by default. Set `SAMPLER=ddpm`
for stochastic sampling. Both support 1–1,000 steps. As in the original SD-VAE
script, `CFG_SCALE=0` uses the class label alone. Values above 1 enable CFG on
all four channels.

```bash
CONFIG=sdvae T=250 bash evaluate.sh
CONFIG=sdvae SAMPLER=ddpm T=100 CFG_SCALE=1.5 bash evaluate.sh
```

Both recipes load EMA weights from `checkpoints/0080000.pt` by default. Use
`RESULTS_DIR` and `CHECKPOINT_STEP` to select a different run or update. Each scale
generates 50,000 images and needs about 9.2 GiB for the archive plus space for
PNGs. Find `metrics.json` under the run’s `evaluation/` directory, for example
`evaluation/ddim/t250/cfg0/` for SD-VAE.

## Self-guidance

This option applies to VA-VAE only. [Self-guidance](../evaluation/recursion_guidance.py) compares the final two passes at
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

### SD-VAE controlled experiments

The three-layer model uses width 768, 12 heads, LayerNorm and SwiGLU without
RoPE or QK normalization. Each image draws a uniform timestep from 1,000 linear
noise levels. The [diffusion objective](../runtime/diffusion.py) supervises the
last pass with noise MSE and uses fixed variance. Optional adaptive recursion gives
more passes to lower noise levels. Class dropout is sampled on each pass.

AdamW uses a learning rate of 0.0001, betas (0.9, 0.999), zero weight decay and
gradient clipping at norm 1. Both recipes use BF16 training and EMA decay 0.9999.

### VA-VAE scaling experiments

| Setting | ImageNet 256 × 256 |
| --- | --- |
| Denoiser | 186,453,009 parameters, width 1,152, 16 heads |
| Image tokens | 256 tokens on a 16 × 16 grid |
| Optimizer | AdamW, learning rate 0.0002, betas (0.9, 0.95), zero weight decay |
| Sampling | EMA decay 0.9999, Euler timestep shift 0.3 |

The [trainer](../runtime/train.py) draws each image’s flow time independently
from a sigmoid-transformed standard normal. This gives an average of 4.9717 passes
during training. The model sorts the batch by depth, removes each image after
its final pass and restores the original order. Each image keeps the same class
dropout decision across passes. The loss combines velocity MSE and cosine distance.
Gradients flow through every executed pass.

[Default CFG](../evaluation/scheduled_cfg.py) starts at flow time 0.11 and applies to
the first three latent channels. The remaining 29 channels keep their original predictions.
