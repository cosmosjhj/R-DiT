import gzip
import importlib.util
import io
import json
import tarfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

spec = importlib.util.spec_from_file_location(
    "prepare_pretraining", Path(__file__).parents[1] / "scripts/prepare_pretraining.py"
)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def inventory(storage, name, files):
    root = storage / "raw" / name
    payload = {
        "revision": "fixture-v1",
        "files": [
            {"path": str(f.relative_to(root)), "size": f.stat().st_size, "sha256": prep.sha256(f)}
            for f in files
        ],
    }
    prep.save_json(root / "download-inventory.json", payload)
    return payload


def test_pair_identity_caption_selection_and_corrupt_exclusion(tmp_path):
    storage, out = tmp_path / "storage", tmp_path / "prepared"
    cc = storage / "raw/cc12m_images_archive"
    cc.mkdir(parents=True)
    buffer = io.BytesIO()
    Image.new("RGB", (23, 17), (30, 90, 150)).save(buffer, format="PNG")
    image = buffer.getvalue()
    with tarfile.open(cc / "0.tar", "w") as tar:
        for key, data in [
            ("correct", image),
            ("wrong_url", image),
            ("missing", image),
            ("corrupt", b"broken"),
        ]:
            for suffix, payload in [
                ("png", data),
                ("json", json.dumps({"key": key, "url": "url-" + key}).encode()),
            ]:
                member = tarfile.TarInfo(key + "." + suffix)
                member.size = len(payload)
                tar.addfile(member, io.BytesIO(payload))
    inv = inventory(storage, "cc12m_images_archive", [cc / "0.tar"])
    captions = storage / "raw/cc12m_captions"
    captions.mkdir()
    with gzip.open(captions / "train.jsonl.gz", "wt") as f:
        for key in ["correct", "wrong_url", "corrupt"]:
            f.write(
                json.dumps(
                    {
                        "key": key,
                        "url": "different" if key == "wrong_url" else "url-" + key,
                        "status": "success",
                        "caption_llava": "Recaption " + key,
                    }
                )
                + "\n"
            )
    inventory(storage, "cc12m_captions", [captions / "train.jsonl.gz"])
    prep.build_captions(storage, out, "cc12m")
    task = (str(storage), str(out), "cc12m", 0, inv["files"][0])
    matched = prep.match_shard(task)
    assert matched["matched"] == 2 and matched["raw_rows"] == 4
    assert matched["exclusions"] == {"key_or_url_mismatch": 1, "missing_caption": 1}
    audited = prep.audit_shard(task)
    assert audited["samples"] == 1 and audited["decode_exclusions"] == {"corrupt_or_unsupported_image": 1}
    rows = pq.read_table(audited["index"]).to_pylist()
    assert rows[0]["key"] == "correct" and rows[0]["caption"] == "Recaption correct"
    assert next(iter(prep.image_records(audited, rows)))[1] == image
    assert prep.audit_shard(task) == audited
    loader_spec = importlib.util.spec_from_file_location(
        "indexed_data", Path(__file__).parents[1] / "recursive/indexed_data.py"
    )
    loader = importlib.util.module_from_spec(loader_spec)
    loader_spec.loader.exec_module(loader)
    assert list(loader.encoded_samples(audited)) == [("correct", image, "Recaption correct")]

    flux = storage / "raw/fluxreason"
    flux.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "a", "image": {"bytes": image, "path": None}},
                {"id": "b", "image": {"bytes": image, "path": None}},
            ]
        ),
        flux / "0.parquet",
    )
    finv = inventory(storage, "fluxreason", [flux / "0.parquet"])
    fc = storage / "raw/fluxreason_captions"
    fc.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"key": "a", "caption1": "first", "caption2": None, "caption3": "third"},
                {"key": "b", "caption1": "second", "caption2": "", "caption3": "fourth"},
            ]
        ),
        fc / "0.parquet",
    )
    inventory(storage, "fluxreason_captions", [fc / "0.parquet"])
    prep.build_captions(storage, out, "fluxreason")
    task = (str(storage), str(out), "fluxreason", 0, finv["files"][0])
    assert prep.match_shard(task)["matched"] == 2
    report = prep.audit_shard(task)
    rows = pq.read_table(report["index"]).to_pylist()
    assert rows[0]["caption"] == ["first", "third"][zlib.crc32(b"a") % 2]
    assert rows[1]["caption"] == ["second", "fourth"][zlib.crc32(b"b") % 2]
    assert [data for _, data in prep.image_records(report, rows)] == [image, image]
    assert [(key, data) for key, data, _ in loader.encoded_samples(report)] == [
        ("a", image),
        ("b", image),
    ]
    manifest = tmp_path / "data-audit.json"
    prep.save_json(
        manifest,
        {
            "status": "complete",
            "stage": "audit",
            "total_samples": 3,
            "datasets": [{"shards": [audited]}, {"shards": [report]}],
        },
    )
    from t2i.vendor.looped_dit.data import make_loader

    cfg = SimpleNamespace(
        dataset="indexed",
        index_manifest=str(manifest),
        text_encoder="local-tokenizer",
        prompt_length=4,
        image_size=16,
        seed=1,
        shuffle_buffer=2,
        micro_batch_size=2,
        num_workers=0,
        prefetch_factor=1,
    )
    from unittest.mock import patch

    tokens = SimpleNamespace(
        input_ids=torch.tensor([[1, 2, 0, 0]]), attention_mask=torch.tensor([[1, 1, 0, 0]])
    )
    with patch(
        "t2i.recursive.indexed_data.AutoTokenizer.from_pretrained", return_value=lambda *a, **kw: tokens
    ):
        batch = next(iter(make_loader(cfg)))
    assert batch["pixel_values"].shape == (2, 3, 16, 16)
    assert batch["attention_mask"].shape == (2, 4)

    shards = [
        {"dataset": "cc12m" if i % 2 else "fluxreason", "shard": i, "samples": 10 + i} for i in range(17)
    ]
    bins, totals = loader.balanced_partitions(shards, 8)
    assert len({(s["dataset"], s["shard"]) for group in bins for s in group}) == 17
    assert sum(totals) == sum(s["samples"] for s in shards)
    assert max(totals) - min(totals) <= 26
    with pytest.raises(ValueError, match="Not enough"):
        loader.balanced_partitions(shards, 18)
    with (flux / "0.parquet").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        prep.audit_shard(task)
