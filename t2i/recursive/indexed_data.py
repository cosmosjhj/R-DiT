"""Audited compressed pretraining corpus with the upstream pixel/token transforms."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageFile
from torch.utils.data import IterableDataset, get_worker_info
from torchvision import transforms
from transformers import AutoTokenizer


def balanced_partitions(shards, count):
    """Disjoint workers, balanced by retained samples, across the combined pool."""
    bins, totals = [[] for _ in range(count)], [0] * count
    for shard in sorted(shards, key=lambda s: (-s["samples"], s["dataset"], s["shard"])):
        i = min(range(count), key=lambda j: (totals[j], j))
        bins[i].append(shard)
        totals[i] += shard["samples"]
    if not all(bins):
        raise ValueError("Not enough audited shards for every distributed worker")
    return bins, totals


def encoded_samples(shard):
    path, index = Path(shard["raw_path"]), Path(shard["index"])
    stat = path.stat()
    if stat.st_size != shard["raw_bytes"] or stat.st_mtime_ns != shard["raw_mtime_ns"]:
        raise ValueError(f"Audited raw file changed: {path}")
    if hashlib.sha256(index.read_bytes()).hexdigest() != shard["index_sha256"]:
        raise ValueError(f"Audited index changed: {index}")
    rows = pq.read_table(index).to_pylist()
    if len(rows) != shard["samples"]:
        raise ValueError(f"Audited sample count changed: {index}")
    count = 0
    if shard["dataset"] == "cc12m":
        with path.open("rb") as handle:
            for row in rows:
                handle.seek(row["offset"])
                image = handle.read(row["size"])
                if len(image) != row["size"]:
                    raise OSError(f"Short encoded image read: {row['key']}")
                count += 1
                yield row["key"], image, row["caption"]
    elif shard["dataset"] == "fluxreason":
        wanted = {r["row"]: r for r in rows}
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=128, columns=["id", "image"], use_threads=False
        ):
            for i, item in enumerate(batch.to_pylist()):
                row = wanted.get(offset + i)
                if row is not None:
                    if str(item["id"]) != row["key"]:
                        raise ValueError(f"FLUX row identity changed: {path} {offset + i}")
                    image = item["image"]["bytes"]
                    if not image:
                        raise ValueError(f"Missing encoded image: {row['key']}")
                    count += 1
                    yield row["key"], image, row["caption"]
            offset += len(batch)
    else:
        raise ValueError(f"Unknown dataset: {shard['dataset']}")
    if count != shard["samples"]:
        raise ValueError(f"Incomplete shard: {path}, {count} / {shard['samples']}")


class IndexedStream(IterableDataset):
    def __init__(self, cfg, seed_offset=0, tokenizer=None):
        self.cfg, self.seed_offset = cfg, seed_offset
        audit = json.loads(Path(cfg.index_manifest).read_text())
        if audit["status"] != "complete" or audit["stage"] != "audit":
            raise ValueError("Full-corpus audit must complete before training")
        self.shards = [s for d in audit["datasets"] for s in d["shards"] if s["samples"]]
        if sum(s["samples"] for s in self.shards) != audit["total_samples"]:
            raise ValueError("Corpus sample count mismatch")
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            cfg.text_encoder, model_max_length=cfg.prompt_length, local_files_only=True
        )
        self.transform = transforms.Compose(
            [
                transforms.Resize(cfg.image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(cfg.image_size),
                transforms.PILToTensor(),
            ]
        )

    def convert(self, encoded, caption):
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        with Image.open(io.BytesIO(encoded)) as image:
            pixels = self.transform(image.convert("RGB"))
        tokens = self.tokenizer(
            caption,
            max_length=self.cfg.prompt_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "pixel_values": pixels,
            "input_ids": tokens.input_ids[0].long(),
            "attention_mask": tokens.attention_mask[0].long(),
        }

    def __iter__(self):
        worker = get_worker_info()
        workers, worker_id = (worker.num_workers, worker.id) if worker else (1, 0)
        index = self.rank * workers + worker_id
        files = balanced_partitions(self.shards, self.world * workers)[0][index]
        rng = random.Random(self.cfg.seed + self.seed_offset + index)
        buffer = []
        while True:
            for shard in rng.sample(files, len(files)):
                for _, encoded, caption in encoded_samples(shard):
                    item = (encoded, caption)
                    if len(buffer) < self.cfg.shuffle_buffer:
                        buffer.append(item)
                        continue
                    j = rng.randrange(len(buffer))
                    yield self.convert(*buffer[j])
                    buffer[j] = item
