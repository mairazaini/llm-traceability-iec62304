"""
human_baseline/sample_pairs.py
─────────────────────────────────────────────────────────────────────────────
Draw a stratified 150-pair sample from the dev split for human re-labelling.

Why 150? Power analysis. For Fleiss' kappa with 3 raters and 2 categories,
n=150 gives ~95% CI half-width of approximately ±0.08 around a true kappa
of 0.75, which is enough precision to discriminate "publishable agreement"
(>0.7) from "needs adjudication" (<0.6) at the standard alpha.

Why stratify? The pair space is overwhelmingly negative (~6% positive
prevalence). A uniform random sample of 150 pairs would yield ~9
positives — too few to meaningfully assess agreement on the positive class.
We oversample positives in the human-rated sample to balance the kappa
calculation, then re-weight in the analysis.

Stratification:
    - 75 positives (every positive pair from the dev split, if ≤ 75;
      otherwise stratified random by risk class)
    - 75 negatives (stratified random by risk class)
"""

from __future__ import annotations
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from seed_everything import GLOBAL_SEED


def sample(
    dev_csv: str = "output/splits/dev_pairs.csv",
    out_csv: str = "output/human_baseline/sample_150.csv",
    n_pos: int = 75,
    n_neg: int = 75,
    seed: int = GLOBAL_SEED,
) -> pd.DataFrame:
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)

    dev = pd.read_csv(dev_csv)
    pos = dev[dev["label_pos"] == 1]
    neg = dev[dev["label_pos"] == 0]

    rng = np.random.RandomState(seed)

    # Sample positives. If we have fewer than n_pos positives, take all.
    if len(pos) <= n_pos:
        sampled_pos = pos.copy()
    else:
        sampled_pos = (
            pos.groupby("risk_class", group_keys=False)
               .apply(lambda g: g.sample(
                   n=min(len(g), max(1, n_pos // 3)),
                   random_state=seed
               ))
        )

    # Sample negatives stratified by risk class
    sampled_neg = (
        neg.groupby("risk_class", group_keys=False)
           .apply(lambda g: g.sample(
               n=min(len(g), max(1, n_neg // 3)),
               random_state=seed
           ))
    )

    sample_df = pd.concat([sampled_pos, sampled_neg], ignore_index=True)
    # Shuffle within file so raters do not see positives clustered first
    sample_df = sample_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    sample_df.to_csv(out_csv, index=False)

    print(f"[sample_pairs] Saved {len(sample_df)} pairs to {out_csv}")
    print(f"  Positives: {(sample_df['label_pos']==1).sum()}")
    print(f"  Negatives: {(sample_df['label_pos']==0).sum()}")
    print(f"  By class:  {sample_df['risk_class'].value_counts().to_dict()}")
    return sample_df


if __name__ == "__main__":
    from seed_everything import seed_everything
    seed_everything()
    sample()
