import gzip
import hashlib
import json
import os
import re
import unicodedata
from itertools import islice


def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def hash64(t: str) -> int:
    return int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "big")


def is_val(t: str, permille: int) -> bool:
    """Pembagian train/val per DOKUMEN (deterministik), jadi val tidak bocor ke train."""
    return (hash64(t) % 1000) < permille


def _looks_like_text(t: str) -> bool:
    s = t[:2000]
    if not s:
        return False
    ok = sum(1 for c in s if c.isalpha() or c.isspace())
    return ok / len(s) >= 0.7


def _iter_hf(spec: str):
    from datasets import load_dataset
    parts = spec[3:].split(":")
    repo = parts[0]
    name = parts[1] if len(parts) > 1 else None
    ds = load_dataset(repo, name, split="train", streaming=True)
    for ex in ds:
        yield ex["text"]


def _iter_txt(path: str, doc_chars: int = 4000):
    """File .txt tanpa batas dokumen: gabungkan paragraf jadi 'dokumen' ~doc_chars karakter."""
    buf, size = [], 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for para in f.read().split("\n\n"):
            buf.append(para)
            size += len(para)
            if size >= doc_chars:
                yield "\n\n".join(buf)
                buf, size = [], 0
    if buf:
        yield "\n\n".join(buf)


def _iter_jsonl(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)["text"]
            except (json.JSONDecodeError, KeyError):
                continue


def _iter_local(path: str):
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            yield from _iter_local(os.path.join(path, name))
    elif path.endswith((".jsonl", ".jsonl.gz")):
        yield from _iter_jsonl(path)
    elif path.endswith(".txt"):
        yield from _iter_txt(path)


def _iter_source(spec: str, max_docs=None):
    it = _iter_hf(spec) if spec.startswith("hf:") else _iter_local(spec)
    return islice(it, max_docs) if max_docs else it


def iter_docs(sources, max_docs_per_source=None, min_chars=200, dedup=False):
    """Gabungkan banyak sumber secara round-robin (porsi sama per sumber)."""
    alive = [_iter_source(s, max_docs_per_source) for s in sources]
    seen = set()
    while alive:
        for it in list(alive):
            try:
                raw = next(it)
            except StopIteration:
                alive.remove(it)
                continue
            t = clean_text(raw)
            if len(t) < min_chars or not _looks_like_text(t):
                continue
            if dedup:
                h = hash64(t)
                if h in seen:
                    continue
                seen.add(h)
            yield t
