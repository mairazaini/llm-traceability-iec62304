"""
human_baseline/kappa.py
─────────────────────────────────────────────────────────────────────────────
Compute Fleiss' kappa across three raters.

Fleiss' kappa generalises Cohen's kappa to >2 raters. It corrects raw
percentage agreement for the agreement expected by chance, given the
observed marginal label distribution.

Interpretation (Landis & Koch 1977):
    < 0.00   Poor agreement
    0.00–0.20 Slight
    0.21–0.40 Fair
    0.41–0.60 Moderate
    0.61–0.80 Substantial   ← publishable floor
    0.81–1.00 Almost perfect

Kappa is reported with a 95% bootstrap confidence interval. A point
estimate alone is insufficient — Fleiss' kappa has known small-sample
variance that must be quantified.

INPUT FORMAT
------------
Three CSV files, one per rater:
    output/human_baseline/rater_1.csv    (project author, labels from the
                                          original ground_truth.csv,
                                          restricted to the sample)
    output/human_baseline/rater_2.csv
    output/human_baseline/rater_3.csv

Each file has columns: rater_id, req_id, test_name, label, timestamp.
`label` ∈ {TRUE, FALSE, UNCERTAIN}.

Pairs labelled UNCERTAIN by any rater are excluded from the kappa
calculation and reported separately as the "ambiguity rate."
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters

from seed_everything import GLOBAL_SEED


def _load_rater_labels(rater_id: str) -> pd.DataFrame:
    path = Path(f"output/human_baseline/rater_{rater_id}.csv")
    if not path.exists():
        raise FileNotFoundError(f"Rater file missing: {path}")
    return pd.read_csv(path)


def _build_label_matrix(rater_dfs: list[pd.DataFrame]) -> tuple[np.ndarray, int, int]:
    """
    Merge rater dataframes on (req_id, test_name) and return:
        - matrix of shape (n_pairs, n_raters) with values in {0, 1, 2}
          where 0=FALSE, 1=TRUE, 2=UNCERTAIN
        - n pairs excluded due to UNCERTAIN
        - n pairs included
    """
    # Inner join: a pair counts only if every rater labelled it.
    merged = rater_dfs[0][["req_id", "test_name", "label"]].rename(
        columns={"label": "label_1"})
    for i, df in enumerate(rater_dfs[1:], start=2):
        merged = merged.merge(
            df[["req_id", "test_name", "label"]].rename(
                columns={"label": f"label_{i}"}),
            on=["req_id", "test_name"], how="inner"
        )

    label_to_int = {"FALSE": 0, "TRUE": 1, "UNCERTAIN": 2}
    label_cols = [c for c in merged.columns if c.startswith("label_")]
    for c in label_cols:
        merged[c] = merged[c].str.upper().map(label_to_int)

    # Exclude rows where any rater chose UNCERTAIN
    n_total = len(merged)
    has_uncertain = (merged[label_cols] == 2).any(axis=1)
    excluded = int(has_uncertain.sum())
    merged = merged.loc[~has_uncertain]

    matrix = merged[label_cols].to_numpy(dtype=int)
    return matrix, excluded, len(merged)


def compute_fleiss_kappa(matrix: np.ndarray) -> float:
    """
    Compute Fleiss' kappa from an (n_subjects × n_raters) integer matrix.
    Internally converts to the (n_subjects × n_categories) count matrix
    that statsmodels expects.
    """
    # aggregate_raters returns (table, categories)
    # table[i, c] = number of raters who assigned category c to subject i
    table, _categories = aggregate_raters(matrix)
    return float(fleiss_kappa(table, method="fleiss"))


def bootstrap_kappa_ci(
    matrix: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = GLOBAL_SEED,
) -> tuple[float, float, float]:
    """
    Bootstrap 95% CI for Fleiss' kappa.

    Resample SUBJECTS with replacement, not raters. The raters are fixed;
    the subjects (pairs) are the sampling unit whose variance we want to
    quantify.

    Returns (point_estimate, lower_ci, upper_ci).
    """
    rng = np.random.RandomState(seed)
    n = matrix.shape[0]
    point = compute_fleiss_kappa(matrix)

    kappas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        try:
            kappas[b] = compute_fleiss_kappa(matrix[idx])
        except Exception:
            kappas[b] = np.nan

    kappas = kappas[~np.isnan(kappas)]
    lo = float(np.percentile(kappas, 100 * alpha / 2))
    hi = float(np.percentile(kappas, 100 * (1 - alpha / 2)))
    return point, lo, hi


def main():
    from seed_everything import seed_everything
    seed_everything()

    rater_ids = ["1", "2", "3"]
    dfs = [_load_rater_labels(rid) for rid in rater_ids]

    matrix, excluded, included = _build_label_matrix(dfs)

    print("[kappa] Inter-rater agreement analysis")
    print(f"  Raters: {len(rater_ids)} ({', '.join(rater_ids)})")
    print(f"  Pairs included:  {included}")
    print(f"  Pairs excluded (UNCERTAIN by ≥1 rater): {excluded}")
    print(f"  Ambiguity rate: {excluded / (excluded + included):.1%}")

    point, lo, hi = bootstrap_kappa_ci(matrix)
    print(f"\n  Fleiss' kappa = {point:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")

    if point >= 0.80:
        verdict = "Almost perfect — strong publication evidence"
    elif point >= 0.60:
        verdict = "Substantial — publishable; report it"
    elif point >= 0.40:
        verdict = "Moderate — defensible; discuss limitations explicitly"
    else:
        verdict = "Below publishable threshold — adjudicate disagreements"
    print(f"  Verdict: {verdict}")

    # Pairwise Cohen's kappa for diagnostic purposes
    from sklearn.metrics import cohen_kappa_score
    print("\n  Pairwise Cohen's kappa:")
    for i in range(len(rater_ids)):
        for j in range(i + 1, len(rater_ids)):
            ck = cohen_kappa_score(matrix[:, i], matrix[:, j])
            print(f"    Rater {rater_ids[i]} vs Rater {rater_ids[j]}: {ck:.3f}")


if __name__ == "__main__":
    main()
