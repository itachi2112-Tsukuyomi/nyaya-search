import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.evaluate import ndcg_at_k  # noqa: E402
from nyaya.bm25 import BM25Index  # noqa: E402
from nyaya.search import reciprocal_rank_fusion  # noqa: E402
from nyaya.text import stem, tokenize  # noqa: E402

DOCS = [
    ("d1", "The accused was granted anticipatory bail by the High Court."),
    ("d2", "Bail was refused because the offence was economic in nature. Economic offences are grave."),
    ("d3", "Land acquisition: compensation must reflect the market value of the land."),
    ("d4", "The dying declaration alone can form the basis of conviction."),
]


def test_tokenize_and_stem():
    assert tokenize("The Appellants were CONVICTED under Section 302 IPC") == ["appellant", "convict", "section", "302", "ipc"]
    assert stem("offences") == stem("offence")
    assert stem("498a") == "498a"


def test_bm25_ranks_matching_documents(tmp_path):
    index = BM25Index.build(DOCS, workers=1)
    top = index.search("economic offence bail", k=4)
    assert top[0][0] == "d2" and {d for d, _ in top} == {"d1", "d2"}
    assert index.search("nonexistentterm") == []
    index.save(tmp_path)
    assert BM25Index.load(tmp_path).search("market value compensation")[0][0] == "d3"


def test_bm25_idf_prefers_rare_terms():
    index = BM25Index.build(DOCS + [("d5", "bail bail bail")], workers=1)
    assert index.idf(1) > index.idf(3)


def test_reciprocal_rank_fusion():
    fused = [d for d, _ in reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]])]
    assert fused[0] == "a"            # ranked 1st and 2nd
    assert fused.index("c") < fused.index("b")
    assert set(fused) == {"a", "b", "c", "d"}


def test_ndcg():
    assert ndcg_at_k(["a", "b"], {"a": 1}) == 1.0
    assert 0 < ndcg_at_k(["x", "a"], {"a": 1}) < 1
    assert ndcg_at_k(["x"], {"a": 1}) == 0.0
