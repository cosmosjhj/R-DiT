<h1 align="center">R-DiT: Recursive Diffusion Transformers</h1>

<p align="center">
  <a href="#imagenet-setups">ImageNet setups</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-recursion-works">Method</a> ·
  <a href="#training-and-evaluation">Train &amp; evaluate</a> ·
  <a href="#text-to-image">Compare</a> ·
  <a href="CITATION.cff">Cite</a>
</p>

[![Figure 2. At left, shared Transformer blocks refine a hidden state before a single prediction. At right, the model makes more passes as the image becomes clearer.](docs/figure-2.png)](docs/figure-2.png)

**Figure 2.** Each pass refines the hidden state. R-DiT takes more passes at later
denoising steps. The diagram illustrates 1–4 passes.

<p align="center">
  <a href="docs/t2i/kingfisher-r24.png"><img width="24%" src="docs/t2i/kingfisher-r24.png" title="A wildlife photograph of a turquoise kingfisher perched on a copper-colored branch above a still forest stream. Side profile, vivid orange breast, soft green background, natural morning light." alt="Turquoise kingfisher with an orange breast perched on a branch"></a>
  <a href="docs/t2i/smoke-into-birds-r24.png"><img width="24%" src="docs/t2i/smoke-into-birds-r24.png" title="A vintage steam locomotive emits a cascade of black smoke that transforms into a flock of birds, defying the laws of physics as they take flight in perfect unison, creating a surreal symphony of motion and metamorphosis." alt="A steam locomotive with smoke turning into a flock of birds"></a>
  <a href="docs/t2i/floral-portrait-r24.png"><img width="24%" src="docs/t2i/floral-portrait-r24.png" title="A delicate line art portrait of a woman&#x27;s face in profile, with her hair flowing into abstract floral patterns, created with fine, elegant lines." alt="Line drawing of a profile with flowers woven through the hair"></a>
  <a href="docs/t2i/aurora-r24.png"><img width="24%" src="docs/t2i/aurora-r24.png" title="Under the ethereal glow of the aurora borealis, a solitary figure stands before an illuminated ice igloo, embodying a profound sense of wonder and introspection amidst the serene, otherworldly beauty of the Arctic night." alt="A figure beside a glowing igloo under the northern lights"></a>
</p>

<p align="center">
  <em>Text-to-image samples · <strong>One-layer</strong> R-DiT (B/16) · Adaptive R24</em>
</p>

<details>
<summary>Original prompts for the four samples</summary>

**Kingfisher** — A wildlife photograph of a turquoise kingfisher perched on a copper-colored branch above a still forest stream. Side profile, vivid orange breast, soft green background, natural morning light.

**Smoke into birds** — A vintage steam locomotive emits a cascade of black smoke that transforms into a flock of birds, defying the laws of physics as they take flight in perfect unison, creating a surreal symphony of motion and metamorphosis.

**Floral portrait** — A delicate line art portrait of a woman's face in profile, with her hair flowing into abstract floral patterns, created with fine, elegant lines.

**Northern lights** — Under the ethereal glow of the aurora borealis, a solitary figure stands before an illuminated ice igloo, embodying a profound sense of wonder and introspection amidst the serene, otherworldly beauty of the Arctic night.

</details>

<p align="center">
  <a href="docs/figure-imagenet-comparison.png"><img width="100%" src="docs/figure-imagenet-comparison.png" alt="LightningDiT-XL on the top row and three-layer R-DiT on the bottom row generate matching ImageNet samples of a macaw, a church, strawberries, a sports car, a coral reef and a hot-air balloon."></a>
</p>

<p align="center">
  <strong>LightningDiT-XL</strong> (top, 28 layers, 675.3M parameters) · <strong>R-DiT</strong> (bottom, 3 shared layers, 90.8M parameters)<br>
  <em>Each pair uses the same ImageNet class and initial noise, with guidance tuned per model.</em>
</p>

## ImageNet setups

| ImageNet 256 × 256 | [SD-VAE](configs/sdvae.yaml) · Controlled experiments | [VA-VAE](configs/vavae.yaml) · Scaling experiments |
| --- | --- | --- |
| Latents | 4 × 32 × 32 | 32 × 16 × 16 |
| Patch size | 2 × 2 | 1 × 1 |
| Backbone | Width 768, LayerNorm | Width 1,152, RMSNorm, RoPE, QK-Norm |
| Shared blocks (L) | 3 | 7 |
| Passes per step (R) | Fixed at 4 | Adaptive, 2–6 (mean 4) |
| Training objective | Noise prediction | Flow matching |
| Sampler and steps (T) | DDIM, 250 steps | Euler, 49 updates |

## Quick start

For ImageNet, install the dependencies on Linux with Python 3.12. For text-to-image
training and sampling, see the [`t2i` branch](https://github.com/cosmosjhj/R-DiT/tree/t2i).

```bash
git clone https://github.com/cosmosjhj/R-DiT.git
cd R-DiT
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

<a name="train"></a>
<a name="evaluate"></a>

### Training and evaluation

[Encode ImageNet](docs/imagenet.md#prepare-imagenet) with your chosen autoencoder
and [install the evaluation dependencies](docs/imagenet.md#evaluate). Both setups
train for 80,000 updates by default.

**SD-VAE**

```bash
CONFIG=sdvae L=3 R=4 bash launch.sh
CONFIG=sdvae T=250 bash evaluate.sh
```

**VA-VAE** (default)

```bash
CONFIG=vavae L=7 R=4 DEPTH_MODE=adaptive bash launch.sh
CONFIG=vavae T=49 bash evaluate.sh
```

Setting `R` alone fixes the pass count. Add `DEPTH_MODE=adaptive` to vary it
across denoising steps. Evaluation reads L and R from the checkpoint and uses
`T` for the number of denoising steps.

Evaluation saves metrics for 50,000 images per guidance scale in `metrics.json`.
See the [ImageNet guide](docs/imagenet.md#train) for one-layer runs and checkpoints.

<details>
<summary>Check the installation without data or weights</summary>

Preview the VA-VAE schedule on CPU and check both models.

```bash
python runtime/recursion_schedule.py --R 8 --depth-mode adaptive --T 25
DRY_RUN=1 bash launch.sh
DRY_RUN=1 bash evaluate.sh
OMP_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1 python -m unittest discover -s tests -v
OMP_NUM_THREADS=4 python tests/verify_model.py
```

The last command checks both models’ initial weights and compares batched
predictions with individual predictions.

</details>

## Results

All three models trained on ImageNet 256 × 256 with **VA-VAE** for
**80,000 optimizer updates** (approximately 64 epochs). At similar inference
cost, R-DiT uses **72% fewer parameters** than the 28-block DiT.

| Model | Sampling grid points | Parameters | Inference TFLOPs | FID ↓ |
| --- | ---: | ---: | ---: | ---: |
| R-DiT, 7 shared blocks, adaptive R4 | 50 | 186M | 24.5 | 2.55 |
| DiT, 28 blocks, one pass | 50 | 674M | 23.3 | 2.47 |
| DiT, 7 blocks, one pass | 200 (4×) | 173M | 23.6 | 4.75 |

For VA-VAE, the paper counts grid points and `T` counts Euler updates between them.
The 50-point grid above corresponds to `T=49`.

[![Figure 1. Sampling takes more steps, model scaling adds layers, and recursion reuses layers. Panels (c) and (d) show one-layer R-DiT on ImageNet-256 and text-to-image benchmarks.](docs/figure-1.png)](docs/figure-1.png)

**Figure 1.** Panel (a) shows three ways to increase inference compute. Panel (b)
compares them on ImageNet. The **one-layer** experiments isolate the effect of recursion.

- **(c) ImageNet 256 × 256.** At 80K updates, FID falls from 79.60 at one pass to
  5.67 at 24 passes on average. The diamond marks a longer run with [self-guidance](#self-guidance).
- **(d) Text-to-image.** At 580K updates, GenEval rises from 13.46 at one pass to
  81.12 with adaptive R24. The recursive model uses more compute per update.

### Self-guidance

[Self-guidance](docs/imagenet.md#self-guidance) compares the final two VA-VAE
predictions at the same flow time and class label.

```bash
SELF_GUIDANCE=1 bash evaluate.sh
```

The diamond in Figure 1(c) used a one-layer adaptive R16 model trained for
1M updates. Its original weights are unavailable.

## How recursion works

At each denoising step, the [model](runtime/flow_model.py) passes its hidden state
through the same L blocks R times at a fixed diffusion time. It makes a prediction
after the last pass.

The VA-VAE [adaptive schedule](runtime/recursion_schedule.py) gives later steps more
passes. The [sampler](evaluation/budget_schedule.py) keeps the total at R × T per
guidance branch. With the default R4 and 49 steps, it distributes 196 passes as follows.

| Passes per prediction | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Number of predictions | 6 | 12 | 13 | 12 | 6 |

[Model and training settings](docs/imagenet.md#default-model-training-and-sampling-settings)

## Text-to-image

Each column compares **one-layer B/16** models from Figure 1(d) with the same
prompt and initial noise. Both trained for 580,000 updates. Adaptive R24 uses
more compute per update and averages 24 passes per sampling step.

<p align="center">
  <strong>Fixed R1 · One pass</strong><br>
  <a href="docs/t2i/cat-and-penguins-r1.png"><img width="32%" src="docs/t2i/cat-and-penguins-r1.png" alt="R1, indistinct shapes around a television"></a>
  <a href="docs/t2i/green-couch-r1.png"><img width="32%" src="docs/t2i/green-couch-r1.png" alt="R1, a dark green seat with horizontal bands"></a>
  <a href="docs/t2i/fork-and-book-r1.png"><img width="32%" src="docs/t2i/fork-and-book-r1.png" alt="R1, blurred fork and page shapes"></a>
</p>

<p align="center">
  <strong>Adaptive R24 · 16–32 passes</strong><br>
  <a href="docs/t2i/cat-and-penguins-r24.png"><img width="32%" src="docs/t2i/cat-and-penguins-r24.png" alt="R24, a cat reaches toward two penguins on a television"></a>
  <a href="docs/t2i/green-couch-r24.png"><img width="32%" src="docs/t2i/green-couch-r24.png" alt="R24, a green couch with two back cushions"></a>
  <a href="docs/t2i/fork-and-book-r24.png"><img width="32%" src="docs/t2i/fork-and-book-r24.png" alt="R24, a fork beside an open book"></a>
</p>

<details>
<summary>Comparison prompts, seeds and sampling settings</summary>

All images use the 580K EMA weights, 512 × 512 resolution, 100 Euler steps and
classifier-free guidance scale 6. Benchmark examples use sample zero for each prompt.

| Image | Prompt source | Seed |
| --- | --- | ---: |
| Kingfisher | Custom prompt above | 127 |
| Smoke into birds | PRISM `imagination-083` | 383000 |
| Floral portrait | PRISM `style-079` | 579000 |
| Northern lights | PRISM `affection-077` | 77000 |
| Cat and penguins | COCO 30K `03555` | 3555000 |
| Green couch | GenEval `00290` | 290000 |
| Fork and book | GenEval `00113` | 113000 |

**Cat and penguins** — A cat pawing at the television showing two penguins.

**Green couch** — a photo of a green couch

**Fork and book** — a photo of a fork and a book

</details>

## Acknowledgments

R-DiT builds on [DiT](https://github.com/facebookresearch/DiT/tree/ed81ce2229091fd4ecc9a223645f95cf379d582b) by William Peebles and Saining Xie.
The flow implementation uses [LightningDiT](https://github.com/hustvl/LightningDiT) and [VA-VAE](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2).
For text-to-image generation, we adapt the [MiniT2I](https://github.com/PeppaKing8/minit2i-jax) MMDiT backbone from [Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT).

[Citation](CITATION.cff) · [DiT license](LICENSE.txt) · [Component licenses](licenses/)
