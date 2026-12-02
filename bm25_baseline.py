"""
baselines/bm25_baseline.py
─────────────────────────────────────────────────────────────────────────────
BM25 Okapi lexical retrieval baseline.

BM25 (Robertson & Zaragoza 2009) is the de facto standard lexical baseline
in information retrieval. It improves on TF-IDF in two ways:
    1. Term-frequency saturation: repeated occurrences of a query term
       in a document yield diminishing returns, preventing keyword stuffing
       from dominating the score.
    2. Document-length normalisation: longer documents are penalised
       proportionally, so a short, precise match outranks a long, noisy one.

Including BM25 alongside TF-IDF means the project tests against the
strongest lexical baseline available, not just the weakest one. A reviewer
seeing only TF-IDF as the lexical comparator will (correctly) ask why
BM25 was omitted.
"""

from __future__ import annotations
import re

from rank_bm25 import BM25Okapi


def _tokenise(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9_\s]", " ", text)
    return text.split()


def score_pairs(requirements, tests) -> dict:
    """
    Return dict mapping (req_id, test_name) → continuous BM25 score.
    Used by threshold_tuner for dev-set threshold selection.
    """
    test_list = list(tests)
    corpus = [_tokenise(t["summary"]) for t in test_list]
    bm25 = BM25Okapi(corpus)

    out = {}
    for req in requirements.to_dict("records") if hasattr(requirements, "to_dict") else requirements:
        query = _tokenise(req["description"])
        scores = bm25.get_scores(query)
        for j, test in enumerate(test_list):
            out[(req["req_id"], test["test_name"])] = float(scores[j])
    return out


def predict_bm25(requirements, tests, threshold: float) -> dict:
    """Apply locked threshold to BM25 scores. Returns dict[(req_id, test_name)] → bool."""
    scores = score_pairs(requirements, tests)
    return {k: bool(v >= threshold) for k, v in scores.items()}
