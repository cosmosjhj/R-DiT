"""Download and verify the VA-VAE weights and ImageNet evaluation assets."""

import argparse
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "assets")
    p.add_argument("--only", nargs="+", choices=["decoder.pt", "reference.npz", "inception.pb"])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "evaluation/assets.json").read_text())
    for name, spec in manifest.items():
        if a.only and name not in a.only:
            continue
        algorithm = "sha256" if "sha256" in spec else "md5"
        path = a.output / name
        if path.exists():
            if digest(path, algorithm) != spec[algorithm]:
                raise ValueError(f"Existing asset checksum differs: {path}")
            print(f"Verified {path}")
            continue
        temp = Path(str(path) + ".download")
        with requests.get(spec["url"], stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with temp.open("wb") as f:
                for chunk in response.iter_content(8 * 1024 * 1024):
                    f.write(chunk)
        if digest(temp, algorithm) != spec[algorithm]:
            raise ValueError(f"Checksum mismatch: {temp}")
        temp.replace(path)
        print(f"Downloaded and verified {path}")


if __name__ == "__main__":
    main()
