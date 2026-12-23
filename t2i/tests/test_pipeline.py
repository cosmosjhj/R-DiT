"""Offline end-to-end check with a tiny local T5 and synthetic pixel chunks."""

import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import torch
import yaml
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, T5Config, T5EncoderModel

from t2i.recursive.config import RecursiveConfig


def test_recipes():
    for recipe, limits in {
        "b16_r1": (1, 1),
        "b16_r8": (4, 12),
        "b32_r8": (4, 12),
        "b16_r24": (16, 32),
        "b16_r24_finetune": (16, 32),
    }.items():
        cfg = RecursiveConfig.from_yaml(Path(__file__).parents[1] / "configs" / (recipe + ".yml"))
        schedule = cfg.schedule()
        assert (min(schedule.depths), max(schedule.depths)) == limits
        assert sum(schedule.depths) == 100 * cfg.average_depth
        assert schedule.route(torch.tensor(schedule.grid[:-1])) == tuple(schedule.depths)


def test_tiny_training_resume_and_sampling(tmp_path):
    encoder = tmp_path / "tiny_t5"
    tokens = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "blue": 2, "bird": 3}, unk_token="[UNK]"))
    tokens.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokens, pad_token="[PAD]", unk_token="[UNK]").save_pretrained(
        encoder
    )
    T5EncoderModel(
        T5Config(vocab_size=4, d_model=12, d_kv=4, d_ff=24, num_layers=1, num_heads=3)
    ).save_pretrained(encoder)
    chunk = {
        "pixel_values": torch.randint(256, (2, 3, 16, 16), dtype=torch.uint8),
        "input_ids": torch.tensor([[2, 3, 0, 0], [3, 0, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]]),
    }
    torch.save(chunk, tmp_path / "chunk_000000.pt")
    config = {
        "text_encoder": str(encoder),
        "text_dim": 12,
        "prompt_length": 4,
        "image_size": 16,
        "patch_size": 8,
        "hidden_size": 16,
        "num_heads": 2,
        "head_dim": 8,
        "mlp_ratio": 2,
        "pca_channels": 4,
        "num_workers": 0,
        "shuffle_buffer": 2,
        "chunk_dirs": [str(tmp_path)],
        "batch_size": 2,
        "micro_batch_size": 1,
        "num_steps": 2,
        "log_every": 1,
        "average_depth": 8,
    }
    path = tmp_path / "tiny.yml"
    run = tmp_path / "run"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )

    def launch(*args):
        subprocess.run(
            [sys.executable, "-m", *map(str, args)],
            cwd=Path(__file__).parents[2],
            check=True,
            env=env,
            timeout=120,
        )

    def train(out, *args):
        path.write_text(yaml.safe_dump(config))
        launch(
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            "--module",
            "t2i.recursive.train",
            "--device",
            "cpu",
            "--config",
            path,
            "--output",
            out,
            "--L",
            "2",
            "--R",
            "3",
            "--depth-mode",
            "adaptive",
            "--execute-training",
            *args,
        )

    train(run)
    config["num_steps"] = 3
    train(run, "--resume", run / "checkpoints/checkpoint_0000002.pt")
    assert json.loads((run / "benchmark.json").read_text())["steps"] == 3
    # Verify the stage transition with real WebDataset image and caption decoding.
    image = io.BytesIO()
    Image.new("RGB", (18, 20), "blue").save(image, format="PNG")
    with tarfile.open(tmp_path / "fine.tar", "w") as shard:
        for ext, data in [("png", image.getvalue()), ("txt", b"blue bird")]:
            entry = tarfile.TarInfo("one." + ext)
            entry.size = len(data)
            shard.addfile(entry, io.BytesIO(data))
    config.update(
        num_steps=4,
        warmup_steps=0,
        dataset="webdataset",
        chunk_dirs=[],
        webdataset_sources={"example": {"path": str(tmp_path), "weight": 1}},
    )
    fine = tmp_path / "fine"
    train(fine, "--finetune-from", run / "checkpoints/checkpoint_0000003.pt")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("blue bird\n")
    out = tmp_path / "sample"
    launch(
        "t2i.recursive.sample",
        "--device",
        "cpu",
        "--checkpoint",
        fine / "checkpoints/checkpoint_0000004.pt",
        "--prompts",
        prompts,
        "--T",
        "3",
        "--output",
        out,
    )
    assert Image.open(out / "000000.png").size == (16, 16)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["depths"] == [2, 3, 4]
    assert manifest["unique_multimodal_blocks"] == 2
    assert manifest["total_passes_per_cfg_branch"] == 9
