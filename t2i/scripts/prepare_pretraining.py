#!/usr/bin/env python3
"""Join pinned local pretraining sources and fully audit indexed compressed images.

No image is re-encoded. Each shard receives an atomic Parquet index and report.
Completed shards can be reused after an interruption; source inventories are pinned.
"""

import argparse
import gzip
import hashlib
import io
import json
import sqlite3
import tarfile
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SOURCES = {
    "cc12m": ("cc12m_images_archive", "cc12m_captions"),
    "fluxreason": ("fluxreason", "fluxreason_captions"),
}


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def inventory(storage, name):
    root = Path(storage) / "raw" / name
    inv = json.loads((root / "download-inventory.json").read_text())
    for item in inv["files"]:
        if (root / item["path"]).stat().st_size != item["size"]:
            raise ValueError(f"Raw file missing or wrong size: {root / item['path']}")
    return root, inv


def build_captions(storage, output, dataset):
    root, inv = inventory(storage, SOURCES[dataset][1])
    target = output / dataset / "captions.sqlite"
    report_path = target.with_suffix(".json")
    if target.exists() and report_path.exists():
        report = json.loads(report_path.read_text())
        assert report["revision"] == inv["revision"]
        return report
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA cache_size=-524288")
    db.execute(
        "CREATE TABLE captions (key TEXT PRIMARY KEY, caption TEXT NOT NULL, url TEXT, choice INTEGER) WITHOUT ROWID"
    )
    counts = Counter()
    started = time.time()
    rows = []

    def insert(record):
        rows.append(record)
        counts["retained_rows"] += 1
        if len(rows) >= 10000:
            db.executemany("INSERT INTO captions VALUES (?,?,?,?)", rows)
            db.commit()
            rows.clear()
            if counts["retained_rows"] % 100000 == 0:
                print(
                    json.dumps(
                        dict(
                            stage="captions",
                            dataset=dataset,
                            **counts,
                            elapsed_seconds=time.time() - started,
                        )
                    ),
                    flush=True,
                )

    for item in inv["files"]:
        path = root / item["path"]
        assert sha256(path) == item["sha256"], str(path)
        if dataset == "cc12m":
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    counts["input_rows"] += 1
                    if row.get("status") != "success":
                        counts["not_success"] += 1
                        continue
                    caption = row.get("caption_llava")
                    if not isinstance(caption, str) or not caption.strip():
                        counts["empty_caption"] += 1
                        continue
                    insert((str(row["key"]), caption, row["url"], -1))
        else:
            parquet = pq.ParquetFile(path)
            columns = [n for n in parquet.schema_arrow.names if n.startswith("caption")]
            for batch in parquet.iter_batches(batch_size=2048, columns=["key", *columns]):
                for row in batch.to_pylist():
                    counts["input_rows"] += 1
                    options = [row[c] for c in columns if row[c]]
                    if not options:
                        counts["empty_caption"] += 1
                        continue
                    key = str(row["key"])
                    choice = zlib.crc32(key.encode()) % len(options)
                    insert((key, options[choice], None, choice))
    db.executemany("INSERT INTO captions VALUES (?,?,?,?)", rows)
    db.commit()
    counts["unique_keys"] = db.execute("SELECT count(*) FROM captions").fetchone()[0]
    assert counts["unique_keys"] == counts["retained_rows"]
    db.close()
    tmp.replace(target)
    report = {
        "dataset": dataset,
        "revision": inv["revision"],
        "counts": dict(counts),
        "caption_rule": "success caption_llava"
        if dataset == "cc12m"
        else "nonempty schema-order captions; crc32(str(key)) % count, exactly upstream",
        "duplicate_keys": 0,
        "file_sha256_verified": True,
        "elapsed_seconds": time.time() - started,
    }
    save_json(report_path, report)
    return report


def lookup(db, keys):
    answer = {}
    for begin in range(0, len(keys), 500):
        part = keys[begin : begin + 500]
        sql = (
            "SELECT key,caption,url,choice FROM captions WHERE key IN ("
            + ",".join("?" for _ in part)
            + ")"
        )
        answer.update(
            (key, (caption, url, choice)) for key, caption, url, choice in db.execute(sql, part)
        )
    return answer


INDEX_SCHEMA = pa.schema(
    [
        ("key", pa.string()),
        ("caption", pa.string()),
        ("choice", pa.int16()),
        ("offset", pa.int64()),
        ("size", pa.int64()),
        ("row", pa.int64()),
    ]
)


def write_index(path, rows):
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=INDEX_SCHEMA), tmp, compression="zstd")
    tmp.replace(path)


def match_shard(task):
    storage, output, dataset, number, item = task
    output = Path(output) / dataset
    index = output / "matched" / f"{number:06d}.parquet"
    report_path = index.with_suffix(".json")
    if index.exists() and report_path.exists():
        return json.loads(report_path.read_text())
    path = Path(storage) / "raw" / SOURCES[dataset][0] / item["path"]
    db = sqlite3.connect(f"file:{output / 'captions.sqlite'}?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA cache_size=-32768")
    candidates, exclusions = [], Counter()
    seen = set()
    if dataset == "cc12m":
        records = {}
        with tarfile.open(path, "r:") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                key, _dot, ext = member.name.rpartition(".")
                if ext in ("jpg", "jpeg", "png", "webp"):
                    if key in seen:
                        raise ValueError(f"Duplicate image key {key} in {path}")
                    seen.add(key)
                    records.setdefault(key, {}).update(
                        key=key, offset=member.offset_data, size=member.size, row=-1
                    )
                elif ext == "json":
                    metadata = json.loads(tar.extractfile(member).read())
                    records.setdefault(key, {})["metadata"] = metadata
        captions = lookup(db, list(seen))
        for key, record in records.items():
            if "offset" not in record:
                exclusions["metadata_without_image"] += 1
                continue
            if key not in captions:
                exclusions["missing_caption"] += 1
                continue
            caption, url, choice = captions[key]
            meta = record.pop("metadata", None)
            if meta is None:
                exclusions["missing_image_metadata"] += 1
                continue
            if str(meta.get("key")) != key or meta.get("url") != url:
                exclusions["key_or_url_mismatch"] += 1
                continue
            record.update(caption=caption, choice=choice)
            candidates.append(record)
        raw_rows = len(seen)
    else:
        parquet = pq.ParquetFile(path)
        raw_rows = parquet.metadata.num_rows
        offset = 0
        for batch in parquet.iter_batches(columns=["id"], batch_size=5000):
            keys = [str(k) for k in batch.column(0).to_pylist()]
            captions = lookup(db, keys)
            for i, key in enumerate(keys):
                if key in seen:
                    raise ValueError(f"Duplicate image id {key} in {path}")
                seen.add(key)
                if key not in captions:
                    exclusions["missing_caption"] += 1
                    continue
                caption, _, choice = captions[key]
                candidates.append(
                    {
                        "key": key,
                        "caption": caption,
                        "choice": choice,
                        "offset": -1,
                        "size": -1,
                        "row": offset + i,
                    }
                )
            offset += len(keys)
        assert offset == raw_rows
    db.close()
    accounted = len(candidates) + sum(v for k, v in exclusions.items() if k != "metadata_without_image")
    assert accounted == raw_rows
    index.parent.mkdir(parents=True, exist_ok=True)
    write_index(index, candidates)
    report = {
        "dataset": dataset,
        "shard": number,
        "raw_path": str(path),
        "raw_bytes": item["size"],
        "raw_sha256": item["sha256"],
        "raw_rows": raw_rows,
        "matched": len(candidates),
        "exclusions": dict(exclusions),
        "index": str(index),
        "index_sha256": sha256(index),
        "status": "matched",
    }
    save_json(report_path, report)
    return report


def image_records(report, rows):
    """Read each encoded image using a validated row/offset index."""
    path = Path(report["raw_path"])
    if report["dataset"] == "cc12m":
        with path.open("rb") as f:
            for row in rows:
                f.seek(row["offset"])
                data = f.read(row["size"])
                if len(data) != row["size"]:
                    raise OSError(f"Short image read: {path} {row['key']}")
                yield row, data
    else:
        wanted = {r["row"]: r for r in rows}
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=128, columns=["id", "image"], use_threads=False
        ):
            for i, source in enumerate(batch.to_pylist()):
                row = wanted.get(offset + i)
                if row is not None:
                    if str(source["id"]) != row["key"]:
                        raise ValueError(f"FLUX row identity changed: {path} {offset + i}")
                    image = source["image"]
                    yield row, image.get("bytes") if isinstance(image, dict) else None
            offset += len(batch)


def audit_shard(task):
    _storage, output, dataset, number, _item = task
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = False
    output = Path(output) / dataset
    index = output / "audited" / f"{number:06d}.parquet"
    result = index.with_suffix(".json")
    matched = json.loads((output / "matched" / f"{number:06d}.json").read_text())
    raw = Path(matched["raw_path"])
    stat = raw.stat()
    if index.exists() and result.exists():
        old = json.loads(result.read_text())
        if (
            old["raw_mtime_ns"] == stat.st_mtime_ns
            and old["raw_bytes"] == stat.st_size
            and old["index_sha256"] == sha256(index)
        ):
            return old
        raise ValueError(f"Audited input changed: {raw}")
    assert sha256(raw) == matched["raw_sha256"], str(raw)
    assert sha256(matched["index"]) == matched["index_sha256"]
    rows = pq.read_table(matched["index"]).to_pylist()
    retained, errors = [], []
    counts = Counter()
    for row, encoded in image_records(matched, rows):
        try:
            if not encoded:
                raise ValueError("missing encoded image")
            with Image.open(io.BytesIO(encoded)) as image:
                image.load()
                rgb = image.convert("RGB")
                if min(rgb.size) <= 0:
                    raise ValueError("empty image")
                # Decode every pixel strictly. Actual resize/crop parity is checked
                # against the upstream converter before GPU benchmarking.
                rgb.load()
            retained.append(row)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            counts["corrupt_or_unsupported_image"] += 1
            errors.append({"key": row["key"], "row": row["row"], "reason": repr(error)})
    assert len(retained) + sum(counts.values()) == matched["matched"]
    assert raw.stat().st_mtime_ns == stat.st_mtime_ns and raw.stat().st_size == stat.st_size
    index.parent.mkdir(parents=True, exist_ok=True)
    write_index(index, retained)
    report = dict(
        matched,
        status="audited",
        samples=len(retained),
        decode_exclusions=dict(counts),
        raw_mtime_ns=stat.st_mtime_ns,
        raw_sha256_verified=True,
        index=str(index),
        index_sha256=sha256(index),
        strict_decode=True,
    )
    save_json(index.with_suffix(".exclusions.json"), errors)
    save_json(result, report)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["match", "audit"])
    p.add_argument("--storage-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    reports, tasks = {}, []
    for dataset, (raw_name, _) in SOURCES.items():
        _, inv = inventory(a.storage_root, raw_name)
        if a.stage == "match":
            reports[dataset] = build_captions(a.storage_root, a.output, dataset)
        tasks.extend(
            (str(a.storage_root), str(a.output), dataset, i, item) for i, item in enumerate(inv["files"])
        )
    start = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(match_shard if a.stage == "match" else audit_shard, t) for t in tasks]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 10 == 0 or len(results) == len(tasks):
                progress = {
                    "stage": a.stage,
                    "completed_shards": len(results),
                    "total_shards": len(tasks),
                    "samples": sum(r.get("samples", r["matched"]) for r in results),
                    "elapsed_seconds": time.time() - start,
                }
                save_json(a.output / f"{a.stage}-progress.json", progress)
                print(json.dumps(progress), flush=True)
    datasets = []
    for dataset in SOURCES:
        selected = sorted((r for r in results if r["dataset"] == dataset), key=lambda r: r["shard"])
        counts, decode_counts = Counter(), Counter()
        for r in selected:
            counts.update(r["exclusions"])
            decode_counts.update(r.get("decode_exclusions", {}))
        total = sum(r.get("samples", r["matched"]) for r in selected)
        assert total > 0 and len(selected) == sum(t[2] == dataset for t in tasks)
        unique = set()
        for shard in selected:
            keys = pq.read_table(shard["index"], columns=["key"]).column("key").to_pylist()
            if len(set(keys)) != len(keys) or unique.intersection(keys):
                raise ValueError(
                    f"Duplicate retained identities across shards: {dataset} {shard['shard']}"
                )
            unique.update(keys)
        assert len(unique) == total
        caption_report = json.loads((a.output / dataset / "captions.json").read_text())
        unused_captions = caption_report["counts"]["unique_keys"] - total
        del unique
        datasets.append(
            {
                "name": dataset,
                "files": len(selected),
                "raw_rows": sum(r["raw_rows"] for r in selected),
                "matched": sum(r["matched"] for r in selected),
                "samples": total,
                "exclusions": dict(counts),
                "decode_exclusions": dict(decode_counts),
                "duplicate_retained_keys": 0,
                "caption_keys_without_retained_image": unused_captions,
                "shards": selected,
            }
        )
    report = {
        "status": "complete",
        "stage": a.stage,
        "datasets": datasets,
        "total_samples": sum(d["samples"] for d in datasets),
        "image_storage": "existing compressed raw files, no re-encoding",
        "transform": "RGB, shorter side 512 bicubic, center crop 512; exactly upstream at load time",
        "differences_from_upstream": [
            "strictly reject corrupt/truncated images",
            "retain final incomplete chunk samples",
            "shuffle existing source shards and compressed samples instead of decoded 1024-image tensor chunks",
        ],
        "elapsed_seconds": time.time() - start,
    }
    save_json(a.output / ("data-audit.json" if a.stage == "audit" else "match-summary.json"), report)
    print(json.dumps({k: v for k, v in report.items() if k != "datasets"}), flush=True)


if __name__ == "__main__":
    main()
