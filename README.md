<h1 align="center">R-DiT for Text-to-Image Generation</h1>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="t2i/README.md">Train</a> ·
  <a href="#sample">Sample</a> ·
  <a href="#text-to-image">Compare</a> ·
  <a href="https://github.com/cosmosjhj/R-DiT/tree/main">ImageNet</a>
</p>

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

## Quick start

The [shared MMDiT blocks](t2i/recursive/model.py) update both image and text tokens.
A frozen FLAN-T5-Large encoder supplies the text features. The model generates
512 × 512 images directly in pixel space.

```bash
git clone --branch t2i https://github.com/cosmosjhj/R-DiT.git
cd R-DiT
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r t2i/requirements.txt
```

Preview the schedule or run the CPU tests without downloading data or weights.

```bash
python -m t2i.recursive.train --config t2i/configs/b16_r8.yml --output runs/r8 --dry-run
OMP_NUM_THREADS=2 python -m pytest -q t2i/tests
```

| Configuration | Passes per denoising step |
| --- | --- |
| [B/16 fixed R1](t2i/configs/b16_r1.yml) | 1 |
| [B/16](t2i/configs/b16_r8.yml) and [B/32](t2i/configs/b32_r8.yml) adaptive R8 | 4–12 |
| [B/16 adaptive R24](t2i/configs/b16_r24.yml) | 16–32 |

The presets use one shared block. Set `--L` for the number of blocks and `--R`
for passes per prediction. Add `--depth-mode adaptive` to use R as the sampling average.

The [training guide](t2i/README.md) covers data preparation, pretraining and
fine-tuning. The R24 preset uses the same pass range as the gallery. The original
580K configuration and pretrained weights are unavailable.

## Sample

Use an EMA checkpoint from training and a text file with one prompt per line.

```bash
python -m t2i.recursive.sample \
  --checkpoint runs/r8/checkpoints/checkpoint_0500000.pt \
  --prompts t2i/prompts.txt --output runs/samples --T 100 --cfg-scale 6
```

The sampler reads L and R from the checkpoint. Set `--T` for the number of
diffusion steps (default 100). It writes PNGs and a manifest with the seed and schedule.
The [example prompts](t2i/prompts.txt) follow the order of the four images above.

## Text-to-image

Each column compares **one-layer B/16** models from [Figure 1(d)](docs/figure-1.png) with the same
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
The ImageNet implementation uses [LightningDiT](https://github.com/hustvl/LightningDiT) and [VA-VAE](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2).
For text-to-image generation, we adapt the [MiniT2I](https://github.com/PeppaKing8/minit2i-jax) MMDiT backbone from [Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT).

[Citation](CITATION.cff) · [DiT license](LICENSE.txt) · [Component licenses](licenses/) · [Looped-DiT license](t2i/vendor/looped_dit/LICENSE)
