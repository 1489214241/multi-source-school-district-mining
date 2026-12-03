"""Download the paper release, its input specification and the Chinese BERT vocabulary."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import zipfile

import requests


ROOT = Path(__file__).resolve().parents[1] / "checkpoints" / "mgeo_paper"
MODEL = "https://drive.usercontent.google.com/download?id=1j6S52jkxks4UBsCU8ZgLroqksUYSz5x7&export=download&confirm=t"
RAW = "https://raw.githubusercontent.com/PhantomGrapes/MGeo/main/"
BERT = "https://huggingface.co/google-bert/bert-base-chinese/resolve/main/"
SMALL = {
    "vocab.txt": BERT + "vocab.txt",
    "bert_config.json": BERT + "config.json",
    "gis_config.json": RAW + "resources/gis_config.json",
    "Rerank.yaml": RAW + "configs/Rerank.yaml",
    "paper_rerank.py.txt": RAW + "models/model_rerank.py",
    "paper_xbert.py.txt": RAW + "models/xbert.py",
    "paper_geo.py.txt": RAW + "prepare_data/calculate_geographic_context.py",
    "paper_training.py.txt": RAW + "Rerank.py",
}
SIZE = 2343777628
CHUNK = 8 * 1024 * 1024


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def fetch_small(item):
    name, url = item
    dest = ROOT / name
    if not dest.exists():
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=(12, 50))
                r.raise_for_status()
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise ValueError(f"HTML instead of {name}")
                if name.endswith(".json"):
                    json.loads(r.content)
                tmp = dest.with_suffix(".download")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    return name, {"url": url, "bytes": dest.stat().st_size, "sha256": digest(dest)}


def fetch_range(start):
    end = min(start + CHUNK, SIZE) - 1
    slot = ROOT / "parts" / f"{start:010d}.part"
    if slot.exists() and slot.stat().st_size == end - start + 1:
        return
    for attempt in range(6):
        try:
            url = f"{MODEL}&part_start={start}"
            with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(15, 75)) as r:
                r.raise_for_status()
                if r.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise OSError(f"Unexpected range for {start}: {r.status_code}, {r.headers.get('Content-Range')}")
                tmp = slot.with_suffix(".download")
                with tmp.open("wb") as fh:
                    for data in r.iter_content(1024 * 512):
                        fh.write(data)
                if tmp.stat().st_size != end - start + 1:
                    raise OSError(f"Incomplete range {start}")
                tmp.replace(slot)
            return
        except (requests.RequestException, OSError):
            if attempt == 5:
                raise
            time.sleep(min(9, 2 ** attempt))


def fetch_pooler():
    """The author initializes the reranking pooler from BERT before loading MGeo."""
    import numpy as np
    url = BERT + "model.safetensors"
    ROOT.mkdir(parents=True, exist_ok=True)
    def block(start, end):
        response = requests.get(url, params={"mgeo_range": f"{start}_{end}"}, headers={"Range": f"bytes={start}-{end}"},
                                timeout=(15, 70))
        response.raise_for_status()
        if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
            raise IOError("Pooler byte-range mismatch")
        return response.content
    raw = block(0, 131071)
    length = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8+length])
    tensors = {}
    for key in ("bert.pooler.dense.bias", "bert.pooler.dense.weight"):
        spec = head[key]
        start, end = spec["data_offsets"]
        assert spec["dtype"] == "F32"
        tensors[key.replace("bert.", "text_encoder.")] = np.frombuffer(
            block(8+length+start, 8+length+end-1), dtype="<f4").reshape(spec["shape"])
    out = ROOT / "bert_pooler.npz"
    temp = out.with_suffix(".part")
    with temp.open("wb") as handle:
        np.savez(handle, **tensors)
    temp.replace(out)
    (ROOT / "pooler_source.json").write_text(json.dumps({"url": url, "sha256": digest(out)}), encoding="utf-8")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    fetch_pooler()
    if "--pooler-only" in sys.argv:
        return
    with ThreadPoolExecutor(4) as pool:
        manifest = dict(pool.map(fetch_small, SMALL.items()))
    model = ROOT / "mgeo_pretrain_mm.pth"
    if not model.is_file():
        parts = ROOT / "parts"
        parts.mkdir(exist_ok=True)
        starts = list(range(0, SIZE, CHUNK))
        with ThreadPoolExecutor(6) as pool:
            tasks = [pool.submit(fetch_range, start) for start in starts]
            for n, task in enumerate(as_completed(tasks), 1):
                task.result()
                if n == 1 or n % 20 == 0:
                    print(f"Paper model: {n}/{len(starts)} ranges", flush=True)
        tmp = model.with_suffix(".download")
        with tmp.open("wb") as out:
            for start in starts:
                out.write((parts / f"{start:010d}.part").read_bytes())
        with zipfile.ZipFile(tmp) as bundle:
            assert "archive/data.pkl" in bundle.namelist() and bundle.testzip() is None
        tmp.replace(model)
        for start in starts:
            (parts / f"{start:010d}.part").unlink()
        parts.rmdir()
    assert model.stat().st_size == SIZE
    manifest[model.name] = {"bytes": SIZE, "url": MODEL, "sha256": digest(model)}
    (ROOT / "artifacts.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Verified paper checkpoint", manifest[model.name]["sha256"], flush=True)


if __name__ == "__main__":
    main()
