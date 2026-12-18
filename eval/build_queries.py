"""Build a labelled query set from the Supreme Court Reports' editorial keywords.

Recent reported judgments carry a "List of Keywords" written by the court's
editors (e.g. "Anticipatory bail; Economic offences; ..."). Each sampled
multi-word keyword becomes a query, and every indexed judgment that the
editors tagged with that keyword is labelled relevant. The keyword lists are
removed from the indexed text (nyaya/corpus.py), so a judgment cannot match a
query just by containing its own label.

These are silver labels: judgments without an editorial keyword list (most
older ones) are never labelled relevant, so absolute scores are pessimistic;
comparisons between methods on the same labels are what matter.

    python eval/build_queries.py --n 100
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nyaya.corpus import iter_judgments, keywords  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--limit", type=int, default=25_000)
    ap.add_argument("--min-docs", type=int, default=3)
    ap.add_argument("--max-docs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    tagged: dict[str, set[str]] = defaultdict(set)
    for doc in iter_judgments("data/raw", args.limit):
        for kw in keywords(doc["text"]):
            if 2 <= len(kw.split()) <= 6 and kw.replace(" ", "").isalpha():
                tagged[kw].add(doc["id"])
    candidates = sorted(k for k, docs in tagged.items() if args.min_docs <= len(docs) <= args.max_docs)
    random.Random(args.seed).shuffle(candidates)
    chosen = candidates[: args.n]
    out = Path(__file__).parent
    with (out / "queries.jsonl").open("w") as q, (out / "qrels.tsv").open("w") as r:
        for i, kw in enumerate(chosen, 1):
            qid = f"q{i:03d}"
            q.write(json.dumps({"qid": qid, "query": kw}) + "\n")
            for doc_id in sorted(tagged[kw]):
                r.write(f"{qid}\t{doc_id}\t1\n")
    n_rel = sum(len(tagged[k]) for k in chosen)
    print(f"{len(candidates)} candidate keywords; wrote {len(chosen)} queries with {n_rel} relevance labels")


if __name__ == "__main__":
    main()
