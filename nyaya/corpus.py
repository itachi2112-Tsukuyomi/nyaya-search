"""Reading the downloaded judgments (data/raw/year=YYYY.jsonl)."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

# Editorial keyword lists printed in recent reports. They are removed from the
# searchable text because the evaluation set derives its labels from them.
_KEYWORD_BLOCK = re.compile(r"List of Keywords\s*\n(.*?)(?:\n\s*\n|Case Arising From|Appearances)", re.S)


def iter_judgments(raw_dir: str | Path = "data/raw", limit: int | None = None) -> Iterator[dict]:
    """Yield unique judgments, newest year first, up to `limit`. A few judgments
    are published in two years' archives; the first copy wins."""
    files = sorted(Path(raw_dir).glob("year=*.jsonl"), reverse=True)
    seen: set[str] = set()
    for f in files:
        with f.open() as fh:
            for line in fh:
                if limit is not None and len(seen) >= limit:
                    return
                doc = json.loads(line)
                if doc["id"] in seen:
                    continue
                seen.add(doc["id"])
                yield doc


def keywords(text: str) -> list[str]:
    m = _KEYWORD_BLOCK.search(text[:20000])
    if not m:
        return []
    return [k.strip(" .\n").lower() for k in m.group(1).replace("\n", " ").split(";") if k.strip(" .\n")]


def searchable_text(doc: dict) -> str:
    text = _KEYWORD_BLOCK.sub("\n", doc["text"], count=1)
    return f"{doc.get('title') or ''}\n{text}"


def snippet(text: str, words: int = 60) -> str:
    return " ".join(text.split()[:words])
