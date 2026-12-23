# Training text-to-image R-DiT

Run commands from the repository root after [installation](../README.md#quick-start).
Full training uses BF16-capable CUDA GPUs and NCCL. The examples use four GPUs.
The [model](recursive/model.py) runs two text-only layers once, then reuses
a stack of L multimodal blocks. Each image contributes a single velocity loss at its final pass.

## Prepare data

The indexed loader reads CC12M and FLUX-Reason images directly from compressed
shards. If you have an audited dataset, set `DATA_ROOT` to the directory
containing `data-audit.json` and skip to [pretraining](#pretrain).

The four [pinned sources](manifests/dataset-access.json) require about **2.08 TB**
before indexes and checkpoints. Set the storage path and preview the downloads.

```bash
export STORAGE=/path/to/t2i
export DATA_ROOT="$STORAGE/prepared"
for source in cc12m_images_archive cc12m_captions fluxreason fluxreason_captions; do
  python t2i/scripts/download_data.py "$source" --storage-root "$STORAGE"
done
```

Add `--execute` to the download command to fetch each source. Then match captions
and check image decoding. Keep the raw files in place after indexing.

```bash
python t2i/scripts/prepare_pretraining.py match --storage-root "$STORAGE" --output "$DATA_ROOT"
python t2i/scripts/prepare_pretraining.py audit --storage-root "$STORAGE" --output "$DATA_ROOT"
```

<details>
<summary>Train on your own image-caption pairs</summary>

For WebDataset tar shards, pair each image with a UTF-8 caption sharing its
basename, such as `001.jpg` and `001.txt`. Replace `dataset` and `index_manifest`
in a copy of the configuration with the following settings.

```yaml
dataset: webdataset
webdataset_sources:
  custom:
    path: ${DATA_ROOT}/my_shards
    weight: 1.0
```

For pretokenized data, [make_chunks.py](scripts/make_chunks.py) converts full
chunks from WebDataset shards. Set `dataset: chunks` and `chunk_dirs` to a list
of directories containing the resulting `chunk_*.pt` files.

To stream a Hugging Face dataset with `make_chunks.py --hf-dataset`, install
the [optional dependencies](requirements-hf.txt). This includes the base T2I packages.

```bash
python -m pip install -r t2i/requirements-hf.txt
```

</details>

## Pretrain

```bash
torchrun --standalone --nproc-per-node=4 --module t2i.recursive.train \
  --config t2i/configs/b16_r8.yml --output runs/r8 --execute-training
```

The [R8 recipe](configs/b16_r8.yml) trains for 500,000 updates. The global batch
is 1,024. Choose a microbatch with `--micro-batch` so its product with GPU count
divides 1,024. Each rank needs at least one indexed shard per loader worker.

Override the preset with `--L` shared blocks and `--R` passes through the whole
stack. For example, train three blocks with five passes per prediction.

```bash
torchrun --standalone --nproc-per-node=4 --module t2i.recursive.train \
  --config t2i/configs/b16_r8.yml --output runs/l3-r5 --L 3 --R 5 --execute-training
```

Add `--depth-mode adaptive --depth-span 2` to vary the pass count from 3 to 7
while averaging 5 at inference. Use a separate output directory for each run.
At [sampling](../README.md#sample), `--T 25` gives 25 Euler updates and 125 passes
per guidance branch. L, R and T must be positive integers.

To resume, repeat the training command with `--resume runs/r8/checkpoints/checkpoint_0050000.pt`,
substituting an existing checkpoint. Keep the same world size. Resume restores
optimizer, EMA and RNG state and starts a new data stream seeded by the saved step.

## Fine-tune an R24 model

The [R24 example](configs/b16_r24.yml) uses a linear 16–32 pass schedule.
For this example, first run the pretraining command with `b16_r24.yml` and
`--output runs/r24`. Put captioned tar shards under the four source directories
in the [fine-tuning configuration](configs/b16_r24_finetune.yml), or substitute
your own WebDataset sources. Keep the same GPU count.

```bash
torchrun --standalone --nproc-per-node=4 --module t2i.recursive.train \
  --config t2i/configs/b16_r24_finetune.yml --output runs/r24-finetune \
  --finetune-from runs/r24/checkpoints/checkpoint_0500000.pt --execute-training
```

Fine-tuning continues the optimizer and EMA for 80,000 additional updates.
Use `runs/r24-finetune/checkpoints/checkpoint_0580000.pt` with the
[sampling command](../README.md#sample).

## Implementation

The [schedule](recursive/schedule.py) allocates an exact pass budget on a uniform
Euler grid. Training draws independent flow times per image, so its average depth
can differ from the sampling average. Both guidance branches use the same depth.

The [vendored modules](vendor/looped_dit/) and chunk converter are adapted from
[Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT/tree/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341)
under its [MIT license](vendor/looped_dit/LICENSE).
