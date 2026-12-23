"""Check the optional Hugging Face input without network access."""

import io
import sys

from PIL import Image
import pytest

from t2i.scripts import make_chunks


def test_missing_datasets(tmp_path, monkeypatch, capsys):
    output = tmp_path / "chunks"
    monkeypatch.setattr(make_chunks, "find_spec", lambda name: None)
    monkeypatch.setattr(sys, "argv", ["make_chunks.py", "--hf-dataset", "test", "--out", str(output)])
    with pytest.raises(SystemExit) as exc:
        make_chunks.main()
    assert exc.value.code == 2
    assert "pip install -r t2i/requirements-hf.txt" in capsys.readouterr().err
    assert not output.exists()


def test_stream_local_parquet(tmp_path, monkeypatch):
    datasets = pytest.importorskip("datasets")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    source = tmp_path / "source"
    source.mkdir()
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "blue").save(buf, format="PNG")
    data = datasets.Dataset.from_dict({"id": [7], "image": [buf.getvalue()], "caption": ["blue"]})
    data.to_parquet(str(source / "train.parquet"))
    rows = make_chunks.from_hf_dataset(str(source), "train", "image", "caption", "id")
    assert list(rows) == [("7", buf.getvalue(), "blue")]
