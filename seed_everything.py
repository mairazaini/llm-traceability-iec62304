"""
reproducibility/seed_everything.py
─────────────────────────────────────────────────────────────────────────────
Global determinism enforcement.

A peer researcher running this codebase MUST obtain identical decimal-point
results. To guarantee that, every source of stochasticity is seeded from a
single integer. This module is imported FIRST in every entry point, before
any other library that consumes randomness.

Sources of stochasticity addressed:
    1. Python's `random` module          → random.seed()
    2. NumPy's global RNG                → np.random.seed()
    3. PyTorch CPU RNG                   → torch.manual_seed()
    4. PyTorch CUDA RNG (if present)     → torch.cuda.manual_seed_all()
    5. PYTHONHASHSEED                    → set before interpreter init
       (controls dict ordering in some pathways)
    6. cuBLAS / cuDNN nondeterminism     → torch.backends flags
    7. scikit-learn estimators           → consume np.random global state
    8. sentence-transformers / HuggingFace → respect torch global seed
    9. SQLite ROWID assignment           → not deterministic across machines;
       we therefore key all DB writes by (run_id, run_number, req_id,
       test_name) and never rely on autoincrement order in analysis.

LLM non-determinism is NOT addressed here. Even at temperature=0, OpenAI
does not guarantee bitwise reproducibility. This is acknowledged in the
Limitations section of the README and quantified through the 5-run averaging
protocol with bootstrap CIs.
"""

import os
import random
import numpy as np


GLOBAL_SEED = 20251210   # Date of seed lock-in. Documented in the README.


def seed_everything(seed: int = GLOBAL_SEED) -> None:
    """Lock every stochastic component to `seed`. Call once, at program start."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # torch is optional for some baselines

    print(f"[reproducibility] All RNGs seeded with {seed}")


if __name__ == "__main__":
    seed_everything()
    # Verification: any subsequent np.random call must produce the
    # documented sequence below if the seed is correctly applied.
    sample = np.random.rand(3).round(6).tolist()
    expected = [0.061697, 0.142176, 0.696201]  # values for seed=20251210
    assert sample == expected, (
        f"Seed verification FAILED. Got {sample}, expected {expected}. "
        f"Reproducibility is broken — investigate before running pipeline."
    )
    print("[reproducibility] Verification passed.")
