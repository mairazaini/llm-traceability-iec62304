"""baselines/sbert_baseline.py — SBERT semantic embedding baseline."""
from sentence_transformers import SentenceTransformer, util

_model = None

def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def predict_sbert(requirements, tests, threshold: float = 0.35) -> dict:
    model = _get_model()
    reqs = requirements.to_dict("records") if hasattr(requirements, "to_dict") else requirements
    req_texts = [r["description"] for r in reqs]
    test_texts = [t["summary"] for t in tests]
    re_emb = model.encode(req_texts, convert_to_tensor=True, show_progress_bar=False)
    te_emb = model.encode(test_texts, convert_to_tensor=True, show_progress_bar=False)
    sim = util.cos_sim(re_emb, te_emb).cpu().numpy()
    out = {}
    for i, r in enumerate(reqs):
        for j, t in enumerate(tests):
            out[(r["req_id"], t["test_name"])] = bool(sim[i, j] >= threshold)
    return out
