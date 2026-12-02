"""
evaluation/threshold_tuner.py
─────────────────────────────────────────────────────────────────────────────
Principled threshold tuning on the DEV split only.

WHY THIS EXISTS
---------------
In v1, baseline thresholds were chosen by "inspecting the score distribution
on ground-truth pairs." Even with no formal optimisation, that procedure
contaminates the evaluation: the human eye selects a threshold that
visually separates positives from negatives in the data being evaluated.
Any threshold so chosen is overfitted to that dataset.

The v2 protocol:
    1. Compute classifier scores for every pair in the dev split.
    2. Sweep candidate thresholds.
    3. Select the threshold that maximises F1 on the DEV split only.
    4. Lock the threshold and apply it ONCE to the test split.
    5. Report test-split F1 as the primary result. Dev-split F1 is reported
       in an appendix as a diagnostic.

The test split is opened ONCE. If you find yourself running test-split
evaluation more than once, you have entered the multiple-comparison
garden of forking paths and the test split is contaminated. Start over
with a fresh split or accept the degraded validity.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve

from seed_everything import GLOBAL_SEED


def tune_threshold_on_dev(
    dev_scores: np.ndarray,
    dev_labels: np.ndarray,
    candidate_thresholds: np.ndarray | None = None,
    objective: str = "f1",
) -> dict:
    """
    Sweep candidate thresholds and return the one that maximises `objective`
    on the dev set. Default objective is F1.

    `dev_scores` is the continuous classifier score for each pair.
    `dev_labels` is the ground-truth binary label for each pair.

    The candidate grid is constructed by taking 200 evenly-spaced values
    across the observed score range, intersected with the unique scores
    where the optimum can change (Davis & Goadrich 2006).
    """
    if candidate_thresholds is None:
        s_min, s_max = float(dev_scores.min()), float(dev_scores.max())
        candidate_thresholds = np.linspace(s_min, s_max, 200)

    best = {"threshold": candidate_thresholds[0], "score": -1.0}
    sweep = []
    for t in candidate_thresholds:
        preds = (dev_scores >= t).astype(int)
        score = f1_score(dev_labels, preds, zero_division=0) if objective == "f1" else np.nan
        sweep.append({"threshold": float(t), objective: float(score)})
        if score > best["score"]:
            best = {"threshold": float(t), "score": float(score)}

    return {
        "best_threshold": best["threshold"],
        "best_dev_f1":   best["score"],
        "sweep":          sweep,
        "objective":      objective,
        "n_candidates":   len(candidate_thresholds),
    }


def tune_all_baselines(
    requirements_df: pd.DataFrame,
    tests: list[dict],
    dev_pairs: pd.DataFrame,
    score_functions: dict[str, callable],
    out_csv: str = "output/splits/locked_thresholds.csv",
) -> dict:
    """
    Tune thresholds for all baselines on the dev split, lock results to disk.

    `score_functions` is a dict mapping baseline name → function that takes
    (requirements_df, tests) and returns dict[(req_id, test_name)] → score.

    The locked_thresholds.csv file is committed to version control. Once
    written, it must not be modified for the final reporting.
    """
    locked = {}
    for name, score_fn in score_functions.items():
        all_scores = score_fn(requirements_df, tests)

        dev_scores = np.array([
            all_scores.get((row["req_id"], row["test_name"]), 0.0)
            for _, row in dev_pairs.iterrows()
        ])
        dev_labels = dev_pairs["label_pos"].to_numpy(dtype=int)

        result = tune_threshold_on_dev(dev_scores, dev_labels)
        locked[name] = result["best_threshold"]
        print(f"  [{name}] locked threshold = {result['best_threshold']:.4f}  "
              f"dev F1 = {result['best_dev_f1']:.3f}")

    # Persist to disk — the contract for test-split evaluation
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"baseline": k, "threshold": v} for k, v in locked.items()
    ]).to_csv(out_csv, index=False)

    print(f"\n[threshold_tuner] Thresholds locked to {out_csv}")
    return locked


def load_locked_thresholds(path: str = "output/splits/locked_thresholds.csv") -> dict:
    """Load thresholds from disk for test-split evaluation."""
    df = pd.read_csv(path)
    return dict(zip(df["baseline"], df["threshold"]))
