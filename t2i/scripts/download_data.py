#!/usr/bin/env python3
"""Preview or download one dataset at its pinned revision."""

import argparse
import fcntl
import fnmatch
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORAGE = ROOT / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Source name in manifests/dataset-access.json")
    parser.add_argument("--storage-root", type=Path, default=DEFAULT_STORAGE)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true", help="Actually download the selected source")
    args = parser.parse_args()
    entries = json.loads((ROOT / "manifests/dataset-access.json").read_text())["sources"]
    source = next((s for s in entries if s["name"] == args.source), None)
    if source is None:
        parser.error("Choose one of: " + ", ".join(s["name"] for s in entries))
    target = args.storage_root / "raw" / args.source
    ancestor = target
    while not ancestor.exists():
        ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free
    required = source.get("download_bytes", 0)
    print(
        json.dumps(
            {
                "source": args.source,
                "revision": source.get("revision"),
                "destination": str(target),
                "raw_bytes": required,
                "free_bytes": free,
                "execute": args.execute,
                "note": "Space estimate excludes decoded chunks, other datasets and existing Hugging Face caches.",
            },
            indent=2,
        )
    )
    if not args.execute:
        return
    if not source.get("anonymous_readable") or not required:
        raise SystemExit("Source access/size was not verified")
    if free < required * 1.1:
        raise SystemExit("Insufficient free space for this raw source plus 10% margin")
    from huggingface_hub import HfApi, snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    with (target / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = HfApi(token=False).repo_info(
            source["repo"], repo_type="dataset", revision=source["revision"], files_metadata=True
        )
        files = [
            {"path": p.rfilename, "size": p.size, "sha256": p.lfs.sha256 if p.lfs else None}
            for p in info.siblings
            if any(fnmatch.fnmatch(p.rfilename, pattern) for pattern in source["allow_patterns"])
        ]
        if len(files) != source["matching_files"] or sum(p["size"] for p in files) != required:
            raise SystemExit("Pinned file inventory differs from the reviewed dataset manifest")
        inventory = {"repo": source["repo"], "revision": source["revision"], "files": files}
        (target / "download-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
        snapshot_download(
            repo_id=source["repo"],
            repo_type="dataset",
            revision=source["revision"],
            allow_patterns=source["allow_patterns"],
            local_dir=target,
            max_workers=args.max_workers,
            token=False,
        )
        wrong = [
            p["path"]
            for p in files
            if not (target / p["path"]).is_file() or (target / p["path"]).stat().st_size != p["size"]
        ]
        if wrong:
            raise SystemExit(f"Download incomplete: {len(wrong)} files missing or size-mismatched")
        provenance = {
            **source,
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "verification": "All pinned file paths and byte sizes match; no separate full-corpus SHA256 pass",
            "verified_files": len(files),
            "verified_bytes": required,
        }
        temporary = target / "download-provenance.json.tmp"
        temporary.write_text(json.dumps(provenance, indent=2) + "\n")
        temporary.replace(target / "download-provenance.json")
        print(f"Verified {len(files)} files ({required} bytes) for {args.source}", flush=True)


if __name__ == "__main__":
    main()
