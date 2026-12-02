"""baselines/tfidf_baseline.py — TF-IDF cosine similarity baseline."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def predict_tfidf(requirements, tests, threshold: float = 0.12) -> dict:
    reqs = requirements.to_dict("records") if hasattr(requirements, "to_dict") else requirements
    req_texts = [r["description"] for r in reqs]
    test_texts = [t["summary"] for t in tests]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    vec.fit(req_texts + test_texts)
    sim = cosine_similarity(vec.transform(req_texts), vec.transform(test_texts))
    out = {}
    for i, r in enumerate(reqs):
        for j, t in enumerate(tests):
            out[(r["req_id"], t["test_name"])] = bool(sim[i, j] >= threshold)
    return out
