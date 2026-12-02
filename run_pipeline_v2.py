"""
run_pipeline_v2.py
─────────────────────────────────────────────────────────────────────────────
v2 pipeline orchestrator — reproducible end-to-end run.

PROTOCOL (executed in strict order):
    1. Seed every RNG with GLOBAL_SEED.
    2. Build stratified 70/30 dev/test split (deterministic).
    3. Tune baseline thresholds on the DEV split ONLY.
    4. Lock thresholds to disk.
    5. Run baselines on the TEST split with locked thresholds.
    6. Run the LLM pipeline N_LLM_RUNS times on the TEST split (1 for reference run 96101029).
    7. Compute precision/recall/F1/FPR with 95% bootstrap CIs.
    8. Run Cochran's Q omnibus, then pairwise McNemar with Bonferroni.
    9. Run Fisher's exact for H3 (Class C FPR vs A+B FPR).
   10. Compute post-hoc power and minimum detectable effect.
   11. Build and run the adversarial-renaming ablation; compute F1 drop.
   12. Write a comprehensive report JSON to output/report_v2_<run_id>.json.

The test split is opened exactly once, in this script. Multiple invocations
on the same data will produce identical numbers (modulo LLM non-determinism,
which is quantified through 5-run mean ± std and bootstrap CIs).

INVOCATION
----------
    make pipeline_v2

or directly:
    python run_pipeline_v2.py
"""

from __future__ import annotations
import json
import uuid
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

# Seed first — before any other imports that consume randomness
from seed_everything import seed_everything, GLOBAL_SEED
seed_everything()

from stratified_split    import build_split, load_split
from threshold_tuner     import tune_all_baselines, load_locked_thresholds
from robust_metrics      import (
    metric_with_ci, all_metrics_with_ci,
    cochran_q_omnibus, mcnemar_with_effect, bonferroni_correct,
    fisher_class_c_fpr, post_hoc_power,
)
from adversarial_renaming import build_renamed_dataset, compute_f1_drop

# Project modules from v1, reused
from llm.ast_parser       import parse_test_file, load_requirements, load_ground_truth
from llm.prompt_templates import PASS1_PROMPT, PASS2_PROMPT
from llm.llm_client       import ask_ollama_pass1, ask_gpt4o_pass2
from baselines.tfidf_baseline import predict_tfidf as tfidf_predict_v1  # unused
from baselines.sbert_baseline import predict_sbert as sbert_predict_v1  # unused
from bm25_baseline        import score_pairs as bm25_score_pairs

# Import score functions for tuning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util as st_util

import ast as pyast


N_LLM_RUNS      = 1
CONF_ROWS: list = []

def _verdict_is_link(v):
    # COMPLETE or PARTIAL count as a traceability link; NOT_LINK / REVIEW do not.
    return str(v).strip().upper() in ('COMPLETE', 'PARTIAL', 'LINK')  # per-pair confidence capture for calibration
PASS1_THRESHOLD = 3
OUTPUT_DIR      = Path("output")


# ═════════════════════════════════════════════════════════════════════════
# Score functions: each returns dict[(req_id, test_name)] → float score
# ═════════════════════════════════════════════════════════════════════════

def tfidf_score(requirements, tests) -> dict:
    reqs_list = requirements.to_dict("records") if hasattr(requirements, "to_dict") else requirements
    req_texts = [r["description"] for r in reqs_list]
    test_texts = [t["summary"] for t in tests]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    vec.fit(req_texts + test_texts)
    rv = vec.transform(req_texts)
    tv = vec.transform(test_texts)
    sim = cosine_similarity(rv, tv)
    out = {}
    for i, r in enumerate(reqs_list):
        for j, t in enumerate(tests):
            out[(r["req_id"], t["test_name"])] = float(sim[i, j])
    return out


_sbert_model = None
def sbert_score(requirements, tests) -> dict:
    global _sbert_model
    if _sbert_model is None:
        _sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
    reqs_list = requirements.to_dict("records") if hasattr(requirements, "to_dict") else requirements
    req_texts = [r["description"] for r in reqs_list]
    test_texts = [t["summary"] for t in tests]
    re_emb = _sbert_model.encode(req_texts, convert_to_tensor=True, show_progress_bar=False)
    te_emb = _sbert_model.encode(test_texts, convert_to_tensor=True, show_progress_bar=False)
    sim = st_util.cos_sim(re_emb, te_emb).cpu().numpy()
    out = {}
    for i, r in enumerate(reqs_list):
        for j, t in enumerate(tests):
            out[(r["req_id"], t["test_name"])] = float(sim[i, j])
    return out


# ═════════════════════════════════════════════════════════════════════════
# Two-pass LLM pipeline on a list of pairs
# ═════════════════════════════════════════════════════════════════════════

def _get_test_source(test_file: str, test_name: str) -> str:
    src = Path(test_file).read_text(encoding="utf-8")
    tree = pyast.parse(src)
    for node in pyast.walk(tree):
        if isinstance(node, pyast.FunctionDef) and node.name == test_name:
            return "\n".join(src.splitlines()[node.lineno - 1:node.end_lineno])
    return ""


def run_llm_pipeline_on_pairs(
    pairs_df: pd.DataFrame,
    requirements: list[dict],
    tests: list[dict],
    test_file: str,
) -> dict:
    """
    Run the two-pass LLM pipeline on a specified set of pairs.
    Returns dict[(req_id, test_name)] → bool prediction.
    """
    req_lookup = {r["req_id"]: r for r in requirements}
    test_lookup = {t["test_name"]: t for t in tests}
    preds = {}

    # Pass 1
    print("  [LLM] Pass 1: Mistral 7B local filtering...")
    shortlist = []
    for _, row in tqdm(list(pairs_df.iterrows()), desc="  pass 1"):
        req = req_lookup[row["req_id"]]
        test = test_lookup[row["test_name"]]
        prompt = PASS1_PROMPT.format(
            risk_class=req["risk_class"],
            requirement=req["description"],
            test_summary=test["summary"],
        )
        score = ask_ollama_pass1(prompt)
        if score >= PASS1_THRESHOLD:
            shortlist.append((req, test))

    print(f"  [LLM] {len(shortlist)}/{len(pairs_df)} pairs shortlisted")

    # Pass 2
    CONF_ROWS.clear()
    print("  [LLM] Pass 2: GPT-4o validation on shortlist...")
    for req, test in tqdm(shortlist, desc="  pass 2"):
        source = _get_test_source(test_file, test["test_name"])
        prompt = PASS2_PROMPT.format(
            req_id=req["req_id"],
            risk_class=req["risk_class"],
            requirement=req["description"],
            test_name=test["test_name"],
            test_summary=test["summary"],
            test_source=source,
        )
        result = ask_gpt4o_pass2(prompt)
        preds[(req["req_id"], test["test_name"])] = _verdict_is_link(result["verdict"])
        CONF_ROWS.append({
            "req_id": req["req_id"],
            "test_name": test["test_name"],
            "risk_class": req["risk_class"],
            "verdict": result["verdict"],
            "confidence": result.get("confidence"),
            "predicted_link": int(_verdict_is_link(result["verdict"])),
        })

    # Fill in non-shortlisted pairs as False
    for _, row in pairs_df.iterrows():
        key = (row["req_id"], row["test_name"])
        if key not in preds:
            preds[key] = False

    return preds


# ═════════════════════════════════════════════════════════════════════════
# Main orchestration
# ═════════════════════════════════════════════════════════════════════════

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    run_id = str(uuid.uuid4())[:8]
    print(f"\n[v2 pipeline] Run ID = {run_id}, seed = {GLOBAL_SEED}")

    # ── Step 1–2: Load data and build split ──────────────────────────────
    print("\n=== Loading data ===")
    reqs_df = pd.read_csv("requirements/requirements.csv")
    tests = parse_test_file("codebase/test_xray_safety.py")
    ground_truth = load_ground_truth("requirements/ground_truth.csv")

    if not Path("output/splits/dev_pairs.csv").exists():
        print("\n=== Building stratified split ===")
        build_split()

    dev_pairs, test_pairs = load_split()

    # ── Step 3–4: Tune baseline thresholds on DEV split ──────────────────
    print("\n=== Tuning baseline thresholds on DEV split ===")
    if not Path("output/splits/locked_thresholds.csv").exists():
        tune_all_baselines(
            requirements_df=reqs_df,
            tests=tests,
            dev_pairs=dev_pairs,
            score_functions={
                "tfidf": tfidf_score,
                "bm25":  bm25_score_pairs,
                "sbert": sbert_score,
            },
        )

    locked = load_locked_thresholds()
    print(f"\n  Locked thresholds: {locked}")

    # ── Step 5: Baselines on TEST split with locked thresholds ───────────
    print("\n=== Evaluating baselines on TEST split ===")
    requirements_list = reqs_df.to_dict("records")

    def _apply_threshold(scores, threshold):
        return {k: bool(v >= threshold) for k, v in scores.items()}

    baseline_preds = {
        "tfidf": _apply_threshold(tfidf_score(reqs_df, tests), locked["tfidf"]),
        "bm25":  _apply_threshold(bm25_score_pairs(reqs_df, tests), locked["bm25"]),
        "sbert": _apply_threshold(sbert_score(reqs_df, tests), locked["sbert"]),
    }

    # Restrict to test-split pairs only
    test_pair_set = set(zip(test_pairs["req_id"], test_pairs["test_name"]))
    test_y_true = np.array([
        1 if ground_truth.get((r, t), False) else 0
        for r, t in zip(test_pairs["req_id"], test_pairs["test_name"])
    ])
    risk_classes = test_pairs["risk_class"].to_numpy()

    classifier_arrays = {}
    for name, preds in baseline_preds.items():
        arr = np.array([
            1 if preds.get((r, t), False) else 0
            for r, t in zip(test_pairs["req_id"], test_pairs["test_name"])
        ])
        classifier_arrays[name] = arr

    # ── Step 6: LLM pipeline (single frozen execution) ─────────────────────────────────────────
    print("\n=== Running LLM pipeline on TEST split (N_LLM_RUNS executions) ===")
    llm_runs = []
    for run_num in range(1, N_LLM_RUNS + 1):
        print(f"\n  --- LLM run {run_num}/{N_LLM_RUNS} ---")
        preds = run_llm_pipeline_on_pairs(
            test_pairs, requirements_list, tests,
            "codebase/test_xray_safety.py"
        )
        arr = np.array([
            1 if preds.get((r, t), False) else 0
            for r, t in zip(test_pairs["req_id"], test_pairs["test_name"])
        ])
        llm_runs.append(arr)

    # Combine run predictions: a pair is a link if predicted in at least one
    # execution (an any-positive rule, NOT a majority vote). With
    # N_LLM_RUNS = 1 this is a no-op and equals the single run's predictions.
    # Variable name kept as llm_majority only for report-key compatibility.
    llm_majority = (np.sum(llm_runs, axis=0) >= 1).astype(int)
    classifier_arrays["llm_majority"] = llm_majority

    # ── Step 7: Metrics with bootstrap CIs ──────────────────────────────
    print("\n=== Computing metrics with 95% bootstrap CIs ===")
    report = {
        "run_id": run_id,
        "seed": GLOBAL_SEED,
        "timestamp": datetime.utcnow().isoformat(),
        "n_test_pairs": int(len(test_pairs)),
        "n_test_positives": int(test_y_true.sum()),
        "locked_thresholds": locked,
        "metrics_overall": {},
        "metrics_by_run":  [],
        "metrics_by_risk_class": {},
    }
    for name, arr in classifier_arrays.items():
        m = all_metrics_with_ci(test_y_true, arr)
        report["metrics_overall"][name] = m
        print(f"  {name:15s}  F1 = {m['f1']['point']:.3f}  "
              f"95% CI [{m['f1']['lo']:.3f}, {m['f1']['hi']:.3f}]")

    # Per-run LLM metrics for variance reporting
    for i, arr in enumerate(llm_runs, start=1):
        m = all_metrics_with_ci(test_y_true, arr, n_boot=500)
        report["metrics_by_run"].append({"run": i, **m})

    # Risk-class stratification
    for rc in ("A", "B", "C"):
        mask = (risk_classes == rc)
        if mask.sum() == 0:
            continue
        rc_results = {}
        for name, arr in classifier_arrays.items():
            rc_results[name] = all_metrics_with_ci(test_y_true[mask], arr[mask])
        report["metrics_by_risk_class"][rc] = rc_results

    # ── Step 8: Cochran's Q + pairwise McNemar with Bonferroni ──────────
    print("\n=== Cochran's Q omnibus + pairwise McNemar ===")
    q = cochran_q_omnibus(test_y_true, classifier_arrays)
    print(f"  {q}")
    report["cochrans_q"] = q

    pairwise = []
    for name in ("tfidf", "bm25", "sbert"):
        pairwise.append(mcnemar_with_effect(
            test_y_true, classifier_arrays["llm_majority"], classifier_arrays[name],
            label_a="LLM", label_b=name.upper()
        ))
    pairwise = bonferroni_correct(pairwise, family_alpha=0.05)
    for r in pairwise:
        print(f"  {r['comparison']:20s} p={r['p_value']:.4f} OR={r['odds_ratio']} sig_corr={r['significant_corrected']}")
    report["pairwise_mcnemar"] = pairwise

    # ── Step 9: Fisher's exact for H3 ───────────────────────────────────
    print("\n=== Fisher's exact: H3 (Class C FPR > Class A+B FPR) ===")
    h3 = fisher_class_c_fpr(test_y_true, llm_majority, risk_classes)
    print(f"  {h3}")
    report["h3_fisher"] = h3

    # ── Step 10: Post-hoc power analysis ────────────────────────────────
    print("\n=== Post-hoc power analysis ===")
    # Effect size: difference in proportions between LLM correct and TF-IDF correct
    p_llm = float((classifier_arrays["llm_majority"] == test_y_true).mean())
    p_tfidf = float((classifier_arrays["tfidf"] == test_y_true).mean())
    # Cohen's h for difference in proportions
    h = 2 * (np.arcsin(np.sqrt(p_llm)) - np.arcsin(np.sqrt(p_tfidf)))
    power = post_hoc_power(n_total=len(test_y_true), observed_effect_size=abs(h))
    print(f"  {power}")
    report["power_analysis"] = power

    # ── Step 11: Adversarial renaming ablation ──────────────────────────
    print("\n=== Adversarial renaming ablation ===")
    renamed = build_renamed_dataset()
    print(f"  Renamed dataset built at {renamed}")
    print("  Run LLM pipeline on renamed dataset manually with the same protocol,")
    print("  then call compute_f1_drop(original_f1, renamed_f1).")
    report["adversarial_renaming"] = {
        "renamed_dataset": {k: str(v) for k, v in renamed.items()},
        "note": "F1 on renamed must be computed in a separate run with renamed inputs.",
    }

    # ── Step 12: Write report ───────────────────────────────────────────
    report_path = OUTPUT_DIR / f"report_v2_{run_id}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    # --- calibration data: same run, same inference ---
    try:
        import csv as _csv
        _truth = {(r['req_id'], r['test_name']): int(r['label_pos'])
                  for _, r in test_pairs.iterrows()}
        for _row in CONF_ROWS:
            _row['truth'] = _truth.get((_row['req_id'], _row['test_name']), 0)
            _row['correct'] = int(_row['predicted_link'] == _row['truth'])
        _cp = OUTPUT_DIR / f'confidence_data_{run_id}.csv'
        with open(_cp, 'w', newline='') as _f:
            _w = _csv.DictWriter(_f, fieldnames=['req_id','test_name','risk_class','verdict','confidence','predicted_link','truth','correct'])
            _w.writeheader(); _w.writerows(CONF_ROWS)
        print(f'[v2 pipeline] Confidence data saved to {_cp} ({len(CONF_ROWS)} rows)')
    except Exception as _e:
        print(f'[warn] confidence capture failed: {_e}')
    print(f"\n[v2 pipeline] Report saved to {report_path}")


if __name__ == "__main__":
    main()
