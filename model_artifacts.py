"""Pinned Hugging Face artifacts; never mirror alternate checkpoints or caches."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("version") != 1 or manifest.get("format") != "huggingface-safetensors":
        raise ValueError("Unsupported SAM artifact manifest")
    names = set()
    for item in manifest["artifacts"]:
        name = item["name"]
        if Path(name).name != name or name in names or name in {".", ".."}:
            raise ValueError("Invalid SAM artifact name")
        if item["size"] < 1 or len(item["sha256"]) != 64:
            raise ValueError("Invalid SAM artifact integrity record")
        names.add(name)
    if not {"config.json", "model.safetensors", "processor_config.json", "tokenizer.json"} <= names:
        raise ValueError("SAM manifest is incomplete")
    return manifest


def verify(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError("SAM artifact size mismatch: " + item["name"])
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != item["sha256"]:
        raise ValueError("SAM artifact checksum mismatch: " + item["name"])


def ensure_artifacts(directory, manifest, *, fetch=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for item in manifest["artifacts"]:
        target = directory / item["name"]
        if not target.exists():
            if fetch is None:
                raise FileNotFoundError("Missing SAM artifact: " + item["name"])
            fd, temporary = tempfile.mkstemp(prefix=".sam-download-", dir=directory)
            os.close(fd)
            try:
                fetch(item["name"], temporary)
                verify(Path(temporary), item)
                os.replace(temporary, target)
                downloaded += item["size"]
            finally:
                Path(temporary).unlink(missing_ok=True)
        else:
            verify(target, item)
    return downloaded
