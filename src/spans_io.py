"""Read/write span files (JSONL: one document per line)."""
from __future__ import annotations

import json


def write_jsonl(path, docs):
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def text_key(text: str) -> str:
    """Stable id of a text (md5), to join model predictions made elsewhere (Colab) back to texts."""
    import hashlib

    return hashlib.md5((text or "").encode("utf-8")).hexdigest()


def spans_by_id(path) -> dict:
    """{doc_id: spans} from a predictions JSONL (src.train_ner predict / src.snorkel_ner)."""
    return {str(d["doc_id"]): d.get("spans", []) for d in read_jsonl(path)}
