"""Download Supreme Court of India judgments and extract their text.

Source: the "Indian Supreme Court Judgments" open dataset on AWS
(s3://indian-supreme-court-judgments, CC-BY-4.0). Each year is published as a
tar of English PDFs plus a parquet file of case metadata.

The script streams each year's tar (PDFs are never written to disk except as a
short-lived temp file for pdftotext), extracts text with poppler's `pdftotext`,
joins it with the metadata and writes one JSON line per judgment to
`data/raw/year=YYYY.jsonl`. Years are fetched newest-first until `--limit`
judgments with usable text have been collected. Finished years are skipped on
re-runs, so the script is resumable.

    python scripts/download_judgments.py --limit 25000 --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd

BUCKET = "https://indian-supreme-court-judgments.s3.amazonaws.com"
INDEX_URL = BUCKET + "/data/tar/year={year}/english/english.index.json"
TAR_URL = BUCKET + "/data/tar/year={year}/english/english.tar"
META_URL = BUCKET + "/metadata/parquet/year={year}/metadata.parquet"

MIN_WORDS = 150  # below this the PDF is a scan without a text layer, or a stub


def fetch(url: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network hiccups: back off and retry
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def year_file_count(year: int) -> int:
    try:
        return json.loads(fetch(INDEX_URL.format(year=year)))["file_count"]
    except Exception:  # noqa: BLE001
        return 0


def load_metadata(year: int) -> dict[str, dict]:
    df = pd.read_parquet(io.BytesIO(fetch(META_URL.format(year=year))))
    cols = ["title", "petitioner", "respondent", "judge", "author_judge", "citation",
            "case_id", "cnr", "decision_date", "disposal_nature", "path"]
    df = df[[c for c in cols if c in df.columns]]
    out = {}
    for rec in df.to_dict("records"):
        rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        out[rec["path"]] = rec
    return out


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANKS = re.compile(r"\n{3,}")


def clean_text(raw: str) -> str:
    text = raw.replace("\f", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return _BLANKS.sub("\n\n", text).strip()


def pdf_to_text(pdf_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp.flush()
        proc = subprocess.run(["pdftotext", "-enc", "UTF-8", "-q", tmp.name, "-"],
                              capture_output=True, timeout=120)
    return clean_text(proc.stdout.decode("utf-8", errors="replace"))


def process_year(year: int, out_dir: Path, pool: cf.Executor, log) -> int:
    final = out_dir / f"year={year}.jsonl"
    if final.exists():
        n = sum(1 for _ in final.open())
        log(f"{year}: already done ({n} judgments)")
        return n
    meta = load_metadata(year)
    partial = final.with_suffix(".partial")
    futures = []
    req = urllib.request.Request(TAR_URL.format(year=year))
    with urllib.request.urlopen(req, timeout=300) as resp:
        with tarfile.open(fileobj=resp, mode="r|") as tar:
            for member in tar:
                if not member.isfile() or not member.name.lower().endswith(".pdf"):
                    continue
                data = tar.extractfile(member).read()
                path = os.path.basename(member.name)[: -len("_EN.pdf")]
                futures.append((path, pool.submit(pdf_to_text, data)))
    kept = 0
    with partial.open("w") as fh:
        for path, fut in futures:
            try:
                text = fut.result()
            except Exception as exc:  # noqa: BLE001
                log(f"{year}: {path}: pdftotext failed: {exc}")
                continue
            if len(text.split()) < MIN_WORDS:
                continue
            rec = dict(meta.get(path, {"path": path}))
            rec["id"] = path
            rec["year"] = year
            rec["text"] = text
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    partial.rename(final)
    log(f"{year}: wrote {kept} judgments")
    return kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=25000, help="judgments to collect")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="pdftotext processes")
    ap.add_argument("--streams", type=int, default=4, help="years downloaded in parallel")
    ap.add_argument("--newest", type=int, default=time.gmtime().tm_year)
    ap.add_argument("--margin", type=float, default=1.06,
                    help="fetch this many times --limit to allow for PDFs without text")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def log(msg: str) -> None:
        with lock:
            print(time.strftime("%H:%M:%S"), msg, flush=True)

    # Pick years newest-first until the published file count covers the target.
    years, planned = [], 0
    for year in range(args.newest, 1949, -1):
        n = year_file_count(year)
        if n == 0:
            continue
        years.append(year)
        planned += n
        if planned >= args.limit * args.margin:
            break
    log(f"plan: {len(years)} years ({years[0]}..{years[-1]}), ~{planned} PDFs")

    total = 0
    with cf.ProcessPoolExecutor(args.workers) as pool, cf.ThreadPoolExecutor(args.streams) as streams:
        futs = {streams.submit(process_year, y, out_dir, pool, log): y for y in years}
        for fut in cf.as_completed(futs):
            try:
                total += fut.result()
            except Exception as exc:  # noqa: BLE001
                log(f"{futs[fut]}: FAILED {exc!r} (re-run to retry)")
    log(f"done: {total} judgments with text in {out_dir}")
    if total < args.limit:
        print(f"warning: only {total} < {args.limit}; re-run with a larger --margin", file=sys.stderr)


if __name__ == "__main__":
    main()
