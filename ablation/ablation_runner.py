"""ablation/ablation_runner.py — runs ablation variants A, B, C."""
from __future__ import annotations
import json
import uuid
from pathlib import Path

from seed_everything import seed_everything, GLOBAL_SEED
seed_everything()

import numpy as np
import pandas as pd

from stratified_split import load_split
from robust_metrics import all_metrics_with_ci
from llm.ast_parser import parse_test_file, load_ground_truth
from llm.prompt_templates import PASS1_PROMPT, PASS2_PROMPT
from llm.llm_client import ask_ollama_pass1, ask_gpt4o_pass2
from pathlib import Path as _P
import ast as pyast

OUTPUT_DIR = Path("output")
PASS1_THRESHOLD = 3


def _src(test_file, name):
    s = _P(test_file).read_text(encoding="utf-8")
    tree = pyast.parse(s)
    for n in pyast.walk(tree):
        if isinstance(n, pyast.FunctionDef) and n.name == name:
            return "\n".join(s.splitlines()[n.lineno - 1:n.end_lineno])
    return ""


def main():
    reqs = pd.read_csv("requirements/requirements.csv").to_dict("records")
    tests = parse_test_file("codebase/test_xray_safety.py")
    gt = load_ground_truth("requirements/ground_truth.csv")
    req_lookup = {r["req_id"]: r for r in reqs}
    test_lookup = {t["test_name"]: t for t in tests}

    _, test_pairs = load_split()
    y_true = np.array([1 if gt.get((r, t), False) else 0
                       for r, t in zip(test_pairs["req_id"], test_pairs["test_name"])])

    results = {}

    # Ablation A: Mistral on function name only, no GPT-4o
    preds_a = []
    for _, row in test_pairs.iterrows():
        req = req_lookup[row["req_id"]]
        prompt = PASS1_PROMPT.format(risk_class=req["risk_class"],
                                     requirement=req["description"],
                                     test_summary=row["test_name"])
        score = ask_ollama_pass1(prompt)
        preds_a.append(1 if score >= PASS1_THRESHOLD else 0)
    results["ablation_A_no_ast"] = all_metrics_with_ci(y_true, np.array(preds_a), n_boot=500)

    # Ablation C: Mistral with AST summary, Mistral verdict final (no GPT-4o)
    preds_c = []
    for _, row in test_pairs.iterrows():
        req = req_lookup[row["req_id"]]
        t = test_lookup[row["test_name"]]
        prompt = PASS1_PROMPT.format(risk_class=req["risk_class"],
                                     requirement=req["description"],
                                     test_summary=t["summary"])
        score = ask_ollama_pass1(prompt)
        preds_c.append(1 if score >= PASS1_THRESHOLD else 0)
    results["ablation_C_no_gpt4o"] = all_metrics_with_ci(y_true, np.array(preds_c), n_boot=500)

    # Ablation B: GPT-4o on ALL test pairs directly (expensive)
    preds_b = []
    for _, row in test_pairs.iterrows():
        req = req_lookup[row["req_id"]]
        t = test_lookup[row["test_name"]]
        src = _src("codebase/test_xray_safety.py", row["test_name"])
        prompt = PASS2_PROMPT.format(req_id=req["req_id"], risk_class=req["risk_class"],
                                     requirement=req["description"], test_name=row["test_name"],
                                     test_summary=t["summary"], test_source=src)
        r = ask_gpt4o_pass2(prompt)
        preds_b.append(1 if r["verdict"] == "LINK" else 0)
    results["ablation_B_no_pass1"] = all_metrics_with_ci(y_true, np.array(preds_b), n_boot=500)

    out = OUTPUT_DIR / f"ablation_{uuid.uuid4().hex[:8]}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"[ablation] saved to {out}")
    for variant, m in results.items():
        print(f"  {variant:22s} F1={m['f1']['point']:.3f} [{m['f1']['lo']:.3f}-{m['f1']['hi']:.3f}]")


if __name__ == "__main__":
    main()
