#!/usr/bin/env python3
"""Run provenance: what produced a result file (code version, library versions, data fingerprints, seed). Written next to every
result so that a number can be traced to the exact code and inputs that created it."""
import datetime
import hashlib
import json
import platform
import subprocess
from pathlib import Path


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def collect(data_files=(), seed=None, extra=None):
    libs = {}
    for name in ("numpy", "pandas", "sklearn", "torch", "transformers", "datasets", "faiss", "sentence_transformers"):
        try:
            libs[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            libs[name] = None
    gpu = None
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    return {"utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
            "python": platform.python_version(), "platform": platform.platform(), "gpu": gpu, "libraries": libs,
            "seed": seed, "data_sha256": {str(p): sha256_file(p) for p in data_files if Path(p).exists()}, **(extra or {})}


def write_meta(path, **kwargs):
    Path(path).write_text(json.dumps(collect(**kwargs), indent=2))
