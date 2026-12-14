"""File identities shared by caching, evaluation exports and local checks."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bank-additional-full.csv"


def file_fingerprint(path):
    """Content identity, independent of timestamps and file size."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_fingerprint():
    """Invalidate the trained-model cache when its implementation changes."""
    digest = hashlib.sha256()
    for name in ["pipeline.py", "project_state.py"]:
        digest.update(name.encode("utf-8"))
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()
