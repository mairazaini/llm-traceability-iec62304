"""
evaluation/stratified_split.py
─────────────────────────────────────────────────────────────────────────────
Stratified 70/30 development–test split for the requirement–test pair space.

WHY THIS EXISTS (the critical methodological point)
---------------------------------------------------
In v1 of this project, baseline thresholds (TF-IDF 0.12, SBERT 0.35, BM25
0.50) were set by "inspecting the score distribution on ground-truth pairs."
This is data leakage: any threshold optimised against ground-truth labels
is, by definition, tuned to the evaluation set. The resulting F1 scores are
inflated relative to what a peer researcher would observe on unseen data.

The v2 protocol partitions the 600-pair evaluation space into:
    • Development split (70%) — used EXCLUSIVELY for threshold tuning
    • Test split (30%)        — used EXCLUSIVELY for final reported metrics

The two splits are constructed with stratification on two axes:
    1. IEC 62304 risk class (A / B / C) — preserves class balance
    2. Ground-truth label (positive / negative) — preserves prevalence

Without dual stratification, the small Class C positive cell (≈8–10 pairs
in v1) can be entirely absorbed into one split, producing degenerate
evaluation conditions.

The split is keyed by a deterministic seed and saved to disk as
output/splits/dev_pairs.csv and output/splits/test_pairs.csv. These files
are committed to version control. The test split is opened only once,
when generating the final results table. Any inspection of the test split
during development invalidates the protocol.

ACADEMIC NOTE
-------------
This is the standard practice in machine learning research (Bengio &
Grandvalet 2004; Cawley & Talbot 2010). It is not exotic. Its absence
from the v1 protocol was the single largest credibility issue.
"""

from __future__ import annotations
import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from seed_everything import GLOBAL_SEED


def build_split(
    requirements_csv: str = "requirements/requirements.csv",
    ground_truth_csv: str = "requirements/ground_truth.csv",
    test_size: float = 0.30,
    out_dir: str = "output/splits",
    seed: int = GLOBAL_SEED,
) -> dict:
    """
    Construct a stratified 70/30 dev/test split over the full pair space.

    The pair space is the Cartesian product of all requirements × all tests.
    Each pair has two stratification keys:
        - risk_class: 'A', 'B', or 'C' (from requirements.csv)
        - label_pos:  1 if (req_id, test_name) appears as TRUE in ground
                      truth, else 0

    Returns a dict with keys 'dev_pairs', 'test_pairs', 'stats'.
    Writes both splits to `out_dir`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load requirements
    reqs = pd.read_csv(requirements_csv)
    risk_map = dict(zip(reqs["req_id"], reqs["risk_class"]))

    # Load tests by reading the AST parser output. We use a placeholder list
    # here; in production the test names come from llm.ast_parser.
    # The caller passes `test_names` to override.
    test_names = _discover_test_names()

    # Build full pair space with stratification keys
    all_pairs = []
    gt_set = _load_positive_ground_truth(ground_truth_csv)
    for req_id, rc in risk_map.items():
        for test_name in test_names:
            label_pos = 1 if (req_id, test_name) in gt_set else 0
            stratum = f"{rc}_{label_pos}"   # 6 strata: A_0, A_1, B_0, B_1, C_0, C_1
            all_pairs.append({
                "req_id": req_id,
                "test_name": test_name,
                "risk_class": rc,
                "label_pos": label_pos,
                "stratum": stratum,
            })

    df = pd.DataFrame(all_pairs)

    # Stratified split. Note: StratifiedShuffleSplit handles imbalanced
    # strata but will raise if any stratum has fewer than 2 members.
    # In v1 with 600 pairs this is fine; if scaled to 10,000 pairs the
    # rare strata will be even safer.
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(sss.split(df, df["stratum"]))

    dev_df  = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Write to disk. These files are the contract — they should not change
    # between runs unless the seed or input data changes.
    dev_df.to_csv(out_path / "dev_pairs.csv", index=False)
    test_df.to_csv(out_path / "test_pairs.csv", index=False)

    stats = {
        "total_pairs": len(df),
        "dev_pairs":   len(dev_df),
        "test_pairs":  len(test_df),
        "dev_positives":  int(dev_df["label_pos"].sum()),
        "test_positives": int(test_df["label_pos"].sum()),
        "dev_by_class":  dev_df["risk_class"].value_counts().to_dict(),
        "test_by_class": test_df["risk_class"].value_counts().to_dict(),
        "seed": seed,
    }

    print("[stratified_split] Split constructed:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    return {"dev_pairs": dev_df, "test_pairs": test_df, "stats": stats}


def load_split(out_dir: str = "output/splits") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load existing dev/test split. Raises if not yet constructed."""
    out_path = Path(out_dir)
    dev  = pd.read_csv(out_path / "dev_pairs.csv")
    test = pd.read_csv(out_path / "test_pairs.csv")
    return dev, test


# ── private helpers ────────────────────────────────────────────────────────

def _load_positive_ground_truth(path: str) -> set:
    """Return set of (req_id, test_name) pairs where link_valid == TRUE."""
    positives = set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["link_valid"].strip().upper() == "TRUE":
                positives.add((row["req_id"], row["test_name"]))
    return positives


def _discover_test_names() -> list[str]:
    """
    Parse the test file and return all test_* function names.
    Avoids circular import on llm.ast_parser by re-implementing the walk.
    """
    import ast
    src = Path("codebase/test_xray_safety.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    return sorted([
        n.name for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    ])


if __name__ == "__main__":
    from seed_everything import seed_everything
    seed_everything()
    build_split()
