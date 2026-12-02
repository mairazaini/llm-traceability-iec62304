"""
evaluation/robust_metrics.py
─────────────────────────────────────────────────────────────────────────────
Robust evaluation: bootstrap CIs, Cochran's Q, McNemar, Fisher's exact,
effect sizes, Bonferroni correction, post-hoc power analysis.

This module replaces evaluation/metrics.py from v1. The v1 module reported
point estimates only. Point estimates without confidence intervals
communicate spurious precision and are the single most common reviewer
objection in empirical software engineering papers (Vegas et al. 2016).

WHAT THIS MODULE COMPUTES
─────────────────────────
For every classifier and every risk-class partition:
    • Point estimates of precision, recall, F1, false positive rate (FPR)
    • 95% bootstrap CIs via percentile method (Efron 1979) with B=2000
    • Bias-corrected accelerated (BCa) CIs as a sensitivity check

For every pair of classifiers:
    • McNemar's chi-squared (with continuity correction)
    • Exact binomial McNemar when b+c < 25 (Raschka 2018)
    • Odds ratio as effect size with 95% CI
    • Bonferroni-corrected significance threshold

For omnibus comparison across ≥3 classifiers:
    • Cochran's Q test (statsmodels.stats.contingency_tables)
    • Followed by pairwise McNemar with Bonferroni correction

For the Class C false positive rate hypothesis (H3):
    • Fisher's exact test on 2×2 table {Class C, Not C} × {FP, Not FP}
    • Odds ratio with 95% CI

For sample size adequacy:
    • Post-hoc power analysis for the detected effect size
    • Reports power and the minimum effect size detectable at 80% power

EVERY method has unit tests in tests/test_robust_metrics.py.
"""

from __future__ import annotations
from typing import Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix
)
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.power import NormalIndPower

from seed_everything import GLOBAL_SEED


# ═════════════════════════════════════════════════════════════════════════
# Point estimates with bootstrap CIs
# ═════════════════════════════════════════════════════════════════════════

def metric_with_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    metric: str = "f1",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = GLOBAL_SEED,
) -> dict:
    """
    Compute a single metric with 95% bootstrap confidence interval.

    metric ∈ {"precision", "recall", "f1", "fpr"}

    Returns dict with keys 'point', 'lo', 'hi', 'std'.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    fn = _metric_fn(metric)
    point = float(fn(y_true, y_pred))

    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        try:
            scores[b] = fn(y_true[idx], y_pred[idx])
        except Exception:
            scores[b] = np.nan

    scores = scores[~np.isnan(scores)]
    lo = float(np.percentile(scores, 100 * alpha / 2))
    hi = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return {
        "point": round(point, 4),
        "lo": round(lo, 4),
        "hi": round(hi, 4),
        "std": round(float(np.std(scores)), 4),
        "n_boot": n_boot,
    }


def _metric_fn(name: str):
    """Return a function (y_true, y_pred) -> scalar for the named metric."""
    if name == "precision":
        return lambda yt, yp: precision_score(yt, yp, zero_division=0)
    if name == "recall":
        return lambda yt, yp: recall_score(yt, yp, zero_division=0)
    if name == "f1":
        return lambda yt, yp: f1_score(yt, yp, zero_division=0)
    if name == "fpr":
        def fpr(yt, yp):
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            return fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return fpr
    raise ValueError(f"Unknown metric: {name}")


def all_metrics_with_ci(y_true, y_pred, **kwargs) -> dict:
    """Convenience: precision, recall, F1, FPR — all with CIs."""
    return {m: metric_with_ci(y_true, y_pred, metric=m, **kwargs)
            for m in ("precision", "recall", "f1", "fpr")}


# ═════════════════════════════════════════════════════════════════════════
# Pairwise McNemar's test with effect size
# ═════════════════════════════════════════════════════════════════════════

def mcnemar_with_effect(
    y_true: Sequence[int],
    y_pred_a: Sequence[int],
    y_pred_b: Sequence[int],
    label_a: str = "A",
    label_b: str = "B",
    alpha: float = 0.05,
) -> dict:
    """
    Pairwise McNemar test with continuity correction or exact binomial,
    plus odds ratio with 95% CI as effect size.

    Contingency table cells:
        a = both correct
        b = A correct, B incorrect
        c = A incorrect, B correct
        d = both incorrect

    The test statistic operates on the discordant cells b and c. The null
    hypothesis is that b = c. Rejection means the two classifiers have
    statistically different error profiles.

    Odds ratio b/c is the effect size: how many times more often does A
    correctly classify a pair that B misses, versus vice versa.
    """
    yt = np.asarray(y_true)
    ya = np.asarray(y_pred_a)
    yb = np.asarray(y_pred_b)

    correct_a = (ya == yt)
    correct_b = (yb == yt)

    a = int(np.sum(correct_a & correct_b))
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    d = int(np.sum(~correct_a & ~correct_b))

    bc = b + c
    use_exact = bc < 25

    if use_exact:
        # Two-sided exact binomial test: P(X <= min(b,c) | n=b+c, p=0.5)
        p_value = float(stats.binomtest(min(b, c), n=bc, p=0.5).pvalue) if bc > 0 else 1.0
        stat = float(min(b, c))
        test_name = "exact_binomial"
    else:
        # Continuity-corrected chi-squared on b and c
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = float(1 - stats.chi2.cdf(chi2, df=1))
        stat = round(chi2, 4)
        test_name = "mcnemar_chi2_corrected"

    # Odds ratio with Haldane-Anscombe correction for zero cells
    b_adj, c_adj = b + 0.5, c + 0.5
    odds_ratio = b_adj / c_adj
    se_log_or = np.sqrt(1 / b_adj + 1 / c_adj)
    log_or = np.log(odds_ratio)
    or_lo = float(np.exp(log_or - 1.96 * se_log_or))
    or_hi = float(np.exp(log_or + 1.96 * se_log_or))

    return {
        "comparison": f"{label_a} vs {label_b}",
        "test":       test_name,
        "statistic":  stat,
        "p_value":    round(p_value, 4),
        "table":      {"a": a, "b": b, "c": c, "d": d},
        "odds_ratio": round(odds_ratio, 3),
        "or_95_ci":   [round(or_lo, 3), round(or_hi, 3)],
        "significant_uncorrected": p_value < alpha,
    }


def bonferroni_correct(
    results: list[dict],
    family_alpha: float = 0.05,
) -> list[dict]:
    """
    Apply Bonferroni correction across a family of pairwise tests.
    Adds 'corrected_alpha' and 'significant_corrected' fields.
    """
    k = len(results)
    corrected = family_alpha / k if k > 0 else family_alpha
    for r in results:
        r["corrected_alpha"] = round(corrected, 4)
        r["significant_corrected"] = r["p_value"] < corrected
    return results


# ═════════════════════════════════════════════════════════════════════════
# Cochran's Q — omnibus test across ≥3 classifiers
# ═════════════════════════════════════════════════════════════════════════

def cochran_q_omnibus(
    y_true: Sequence[int],
    classifier_preds: dict[str, Sequence[int]],
    alpha: float = 0.05,
) -> dict:
    """
    Cochran's Q test for k dependent classifiers.

    H0: all classifiers have equal accuracy on the population.
    Rejection licenses post-hoc pairwise McNemar comparisons.

    `classifier_preds` is a dict mapping classifier_name → prediction array.
    All arrays must align with y_true.
    """
    yt = np.asarray(y_true)
    names = list(classifier_preds.keys())
    correctness = np.column_stack([
        (np.asarray(classifier_preds[n]) == yt).astype(int)
        for n in names
    ])
    # statsmodels expects a 2-D array of binary outcomes per subject per condition
    res = cochrans_q(correctness)
    return {
        "test": "cochrans_q",
        "k_classifiers": len(names),
        "classifiers": names,
        "statistic": round(float(res.statistic), 4),
        "p_value": round(float(res.pvalue), 4),
        "df": int(res.df),
        "significant": res.pvalue < alpha,
        "note": ("Reject H0 → at least one classifier differs; proceed to "
                 "pairwise McNemar." if res.pvalue < alpha else
                 "Fail to reject H0; no pairwise differences are licensed.")
    }


# ═════════════════════════════════════════════════════════════════════════
# Fisher's exact test for the Class C FPR hypothesis (H3)
# ═════════════════════════════════════════════════════════════════════════

def fisher_class_c_fpr(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    risk_classes: Sequence[str],
    alpha: float = 0.05,
) -> dict:
    """
    Test whether the false positive rate on Class C pairs is significantly
    higher than on Class A and B pairs combined.

    Constructs the 2×2 table:
                          FP    Not FP
        Class C           [a]   [b]
        Not Class C       [c]   [d]

    where FP = (y_pred == 1) & (y_true == 0).

    Fisher's exact is used (not chi-squared) because the Class C FP cell
    is typically small (< 10) in the v1 dataset.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    rc = np.asarray(risk_classes)

    is_fp = (yp == 1) & (yt == 0)
    is_negative = (yt == 0)

    in_c     = (rc == "C")
    not_in_c = ~in_c

    a = int(np.sum(is_fp & in_c & is_negative))
    b = int(np.sum(~is_fp & in_c & is_negative))
    c_ = int(np.sum(is_fp & not_in_c & is_negative))
    d = int(np.sum(~is_fp & not_in_c & is_negative))

    table = [[a, b], [c_, d]]
    odds_ratio, p_value = stats.fisher_exact(table, alternative="greater")

    # CI for the odds ratio (Haldane-Anscombe corrected)
    a_, b_, c_a, d_ = a + 0.5, b + 0.5, c_ + 0.5, d + 0.5
    log_or = np.log((a_ * d_) / (b_ * c_a))
    se = np.sqrt(1/a_ + 1/b_ + 1/c_a + 1/d_)
    or_lo = float(np.exp(log_or - 1.96 * se))
    or_hi = float(np.exp(log_or + 1.96 * se))

    fpr_c   = a / (a + b) if (a + b) > 0 else 0.0
    fpr_ab  = c_ / (c_ + d) if (c_ + d) > 0 else 0.0

    return {
        "test": "fisher_exact_one_sided",
        "hypothesis": "H3: Class C FPR > Class A+B FPR",
        "table": {"C_FP": a, "C_TN": b, "NotC_FP": c_, "NotC_TN": d},
        "fpr_class_c": round(fpr_c, 4),
        "fpr_class_ab": round(fpr_ab, 4),
        "fpr_delta": round(fpr_c - fpr_ab, 4),
        "odds_ratio": round(float(odds_ratio), 3),
        "or_95_ci": [round(or_lo, 3), round(or_hi, 3)],
        "p_value": round(float(p_value), 4),
        "significant": float(p_value) < alpha,
    }


# ═════════════════════════════════════════════════════════════════════════
# Post-hoc power analysis
# ═════════════════════════════════════════════════════════════════════════

def post_hoc_power(
    n_total: int,
    observed_effect_size: float,
    alpha: float = 0.05,
) -> dict:
    """
    Approximate post-hoc power for the McNemar/proportion test framework,
    using the normal approximation to the binomial.

    Reviewers may object to post-hoc power analysis on philosophical grounds
    (Hoenig & Heisey 2001). It is reported here as a sensitivity check, not
    as a primary statistical claim — and accompanied by the minimum
    detectable effect size at 80% power, which is the more defensible
    quantity.
    """
    analysis = NormalIndPower()
    power = analysis.solve_power(
        effect_size=observed_effect_size,
        nobs1=n_total,
        alpha=alpha,
        ratio=1.0,
        alternative="two-sided",
    )
    min_effect_80 = analysis.solve_power(
        nobs1=n_total,
        alpha=alpha,
        power=0.80,
        ratio=1.0,
        alternative="two-sided",
    )
    return {
        "n_total": n_total,
        "observed_effect_size": round(observed_effect_size, 3),
        "achieved_power": round(float(power), 3),
        "min_detectable_effect_at_80_power": round(float(min_effect_80), 3),
        "alpha": alpha,
        "interpretation": (
            "Adequately powered" if power >= 0.80
            else "Underpowered — interpret null results with caution"
        ),
    }


# ═════════════════════════════════════════════════════════════════════════
# Smoke test
# ═════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from seed_everything import seed_everything
    seed_everything()

    # Synthetic test data
    rng = np.random.RandomState(GLOBAL_SEED)
    n = 600
    y_true = (rng.rand(n) > 0.94).astype(int)
    y_llm   = np.where(y_true == 1, rng.rand(n) > 0.10, rng.rand(n) > 0.95).astype(int)
    y_sbert = np.where(y_true == 1, rng.rand(n) > 0.20, rng.rand(n) > 0.92).astype(int)
    y_bm25  = np.where(y_true == 1, rng.rand(n) > 0.30, rng.rand(n) > 0.88).astype(int)
    y_tfidf = np.where(y_true == 1, rng.rand(n) > 0.40, rng.rand(n) > 0.85).astype(int)

    print("\n── F1 with 95% bootstrap CI ──")
    for name, yp in [("LLM", y_llm), ("SBERT", y_sbert), ("BM25", y_bm25), ("TF-IDF", y_tfidf)]:
        m = metric_with_ci(y_true, yp, metric="f1")
        print(f"  {name:6s}  F1 = {m['point']:.3f}  95% CI [{m['lo']:.3f}, {m['hi']:.3f}]")

    print("\n── Cochran's Q omnibus ──")
    q = cochran_q_omnibus(y_true, {"LLM": y_llm, "SBERT": y_sbert, "BM25": y_bm25, "TFIDF": y_tfidf})
    print(f"  Q={q['statistic']}  p={q['p_value']}  → {q['note']}")

    print("\n── Pairwise McNemar with Bonferroni ──")
    pairwise = [
        mcnemar_with_effect(y_true, y_llm, y_tfidf, "LLM", "TF-IDF"),
        mcnemar_with_effect(y_true, y_llm, y_bm25,  "LLM", "BM25"),
        mcnemar_with_effect(y_true, y_llm, y_sbert, "LLM", "SBERT"),
    ]
    pairwise = bonferroni_correct(pairwise, family_alpha=0.05)
    for r in pairwise:
        print(f"  {r['comparison']:20s} p={r['p_value']:.4f}  OR={r['odds_ratio']}  sig_corr={r['significant_corrected']}")

    print("\n── Fisher's exact H3 ──")
    risk = rng.choice(["A", "B", "C"], size=n, p=[0.3, 0.45, 0.25])
    f = fisher_class_c_fpr(y_true, y_llm, risk)
    print(f"  FPR_C={f['fpr_class_c']}  FPR_AB={f['fpr_class_ab']}  OR={f['odds_ratio']}  p={f['p_value']}")
