"""NDCG@10 and latency for BM25, vector and hybrid retrieval.

    python eval/evaluate.py               # uses eval/queries.jsonl + eval/qrels.tsv
    python eval/evaluate.py --condensed   # score only judged documents

With incomplete (silver) labels most retrieved documents are unjudged and
count as misses. --condensed applies condensed-list evaluation (Sakai, 2007):
each ranking is computed over the full corpus, then unjudged documents
(those not in eval/judged.txt) are removed before computing the metrics.
"""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nyaya.search import Searcher  # noqa: E402


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    relevant = {d for d, g in rels.items() if g > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(Path(__file__).parent / "queries.jsonl"))
    ap.add_argument("--qrels", default=str(Path(__file__).parent / "qrels.tsv"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--condensed", action="store_true", help="drop unjudged documents before scoring")
    ap.add_argument("--judged", default=str(Path(__file__).parent / "judged.txt"))
    ap.add_argument("--depth", type=int, default=300, help="ranking depth before condensing")
    args = ap.parse_args()
    judged = set(open(args.judged).read().split()) if args.condensed else None

    queries = [json.loads(line) for line in open(args.queries)]
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for line in open(args.qrels):
        qid, doc_id, rel = line.split()
        qrels[qid][doc_id] = int(rel)

    searcher = Searcher()
    searcher.search("warm up", "hybrid")
    print(f"{len(queries)} queries, {sum(len(v) for v in qrels.values())} relevance labels"
          + (f", condensed to {len(judged)} judged judgments" if judged else "") + "\n")
    print(f"{'mode':<8} {'NDCG@10':>8} {'Recall@10':>10} {'p50 ms':>8} {'p95 ms':>8}")
    for mode in ("bm25", "vector", "hybrid"):
        ndcgs, recalls, times = [], [], []
        for q in queries:
            if judged:  # rank the same depth in every mode, then condense
                res = searcher.search(q["query"], mode, k=args.depth, depth=args.depth)
            else:
                res = searcher.search(q["query"], mode, args.k)
            ranked = [d for d, _ in res.ids]
            if judged:
                ranked = [d for d in ranked if d in judged]
            ndcgs.append(ndcg_at_k(ranked, qrels[q["qid"]], args.k))
            recalls.append(recall_at_k(ranked, qrels[q["qid"]], args.k))
            times.append(res.took_ms)
        times.sort()
        print(f"{mode:<8} {statistics.mean(ndcgs):>8.3f} {statistics.mean(recalls):>10.3f} "
              f"{times[len(times) // 2]:>8.1f} {times[int(len(times) * 0.95)]:>8.1f}")


if __name__ == "__main__":
    main()
