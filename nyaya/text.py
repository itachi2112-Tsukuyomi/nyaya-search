"""Tokenisation for the BM25 index: lowercase, split on non-alphanumerics,
drop stopwords, light suffix-stripping stemmer. Written from scratch (no NLTK)."""

from __future__ import annotations

import re
from functools import lru_cache

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having
he her here hers herself him himself his how i if in into is it its itself just me more most my myself no
nor not now of off on once only or other our ours ourselves out over own same she should so some such than
that the their theirs them themselves then there these they this those through to too under until up upon
very was we were what when where which while who whom why will with would you your yours yourself
yourselves shall may might must said hereby thereof therein thereto whereas wherein vs v
""".split())

# Ordered (suffix, replacement, min stem length) rules; the first match wins.
_SUFFIXES = (
    ("ational", "ate", 2), ("tional", "tion", 2), ("ization", "ize", 2), ("fulness", "ful", 2),
    ("iveness", "ive", 2), ("ousness", "ous", 2), ("ements", "", 3), ("ement", "", 3), ("ments", "", 3),
    ("ment", "", 3), ("ities", "", 3), ("ity", "", 3), ("ings", "", 3), ("ing", "", 3), ("edly", "", 3),
    ("ed", "", 3), ("ies", "y", 2), ("sses", "ss", 2), ("ness", "", 3), ("ly", "", 3), ("es", "", 3),
    ("s", "", 3),
)


@lru_cache(maxsize=500_000)
def stem(word: str) -> str:
    """Strip one common English suffix, keeping at least a short stem.
    Numbers (section numbers such as 302 or 498a) are left untouched."""
    if len(word) <= 3 or word[0].isdigit():
        return word
    for suffix, repl, min_stem in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= min_stem:
            if suffix == "s" and word.endswith(("ss", "us", "is")):
                return word
            # "taxes" -> "tax", but "offences" -> "offence" (handled by the "s" rule)
            if suffix == "es" and not word.endswith(("ses", "xes", "zes", "ches", "shes")):
                continue
            out = word[: len(word) - len(suffix)] + repl
            # "admitted" -> "admitt" -> "admit"
            if len(out) > 3 and out[-1] == out[-2] and out[-1] not in "lsz":
                out = out[:-1]
            return out
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
