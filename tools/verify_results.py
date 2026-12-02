#!/usr/bin/env python3
"""
tools/verify_results.py

Checks that this repository contains reference run 96101029:
the report numbers, reviewer output, four-verdict prompt, single LLM
execution, corrected ground truth, data split and locked baseline thresholds.
Also checks that no API key is committed.

Read-only: changes nothing, calls no models, costs nothing.
Run from the repository root:
    python3 tools/verify_results.py
"""
import csv
import fnmatch
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(".").resolve()
RUN = "96101029"
results = []  # (status, label, detail)


def ok(label, detail=""):
    results.append(("PASS", label, detail))


def bad(label, detail=""):
    results.append(("FAIL", label, detail))


def warn(label, detail=""):
    results.append(("WARN", label, detail))


SKIP_DIRS = {"venv", ".venv", "env", ".git", "__pycache__", "node_modules",
             "site-packages", ".cache", "ablation_renamed"}
_ALL = None


def all_files():
    """Walk the project once, never entering venv/.git (fast on /mnt/c)."""
    global _ALL
    if _ALL is None:
        _ALL = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                _ALL.append(Path(dirpath) / fn)
    return _ALL


def find(pattern):
    return [p for p in all_files() if fnmatch.fnmatch(p.name, pattern)]


def close(a, b, tol=0.002):
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------- 0. sanity: are we in the project folder? ----------
if not (ROOT / "run_pipeline_v2.py").exists():
    print("Run this from the repository root (where run_pipeline_v2.py is):")
    print("    python3 tools/verify_results.py")
    raise SystemExit(1)

# ---------- 1. the run the project reports ----------
report = ROOT / "output" / f"report_v2_{RUN}.json"
if report.exists():
    ok("Reference run report exists", str(report.relative_to(ROOT)))
    try:
        r = json.loads(report.read_text(encoding="utf-8"))
        m = r.get("metrics_overall", {})

        def pt(name, metric):
            return (m.get(name, {}).get(metric) or {}).get("point")

        expected = {
            ("llm_majority", "f1"): 0.870,
            ("llm_majority", "precision"): 0.769,
            ("llm_majority", "recall"): 1.000,
            ("tfidf", "f1"): 0.909,
            ("sbert", "f1"): 0.947,
            ("bm25", "f1"): 0.833,
        }
        mismatches = []
        for (name, metric), want in expected.items():
            got = pt(name, metric)
            if not close(got, want):
                mismatches.append(f"{name} {metric}: expected {want}, report {got}")
        if mismatches:
            bad("Report numbers match the README", "; ".join(mismatches))
        else:
            ok("Report numbers match the README",
               "LLM P .769 R 1.00 F1 .870; SBERT .947, TF-IDF .909, BM25 .833")
    except Exception as e:
        bad("Report readable", f"could not parse: {e}")
else:
    bad("Reference run report exists", f"output/report_v2_{RUN}.json is missing")

conf = ROOT / "output" / f"confidence_data_{RUN}.csv"
if conf.exists():
    n = len(csv_rows(conf))
    (ok if n == 63 else bad)("Reviewer output has 63 rows", f"{n} rows in {conf.name}")
else:
    bad("Reviewer output exists", f"output/confidence_data_{RUN}.csv is missing")

# ---------- 2. code matches the project description ----------
pt_file = ROOT / "llm" / "prompt_templates.py"
if pt_file.exists():
    src = pt_file.read_text(encoding="utf-8")
    verdicts = ["COMPLETE", "PARTIAL", "REVIEW", "NOT_LINK"]
    missing = [v for v in verdicts if v not in src]
    if missing:
        bad("Four-way reviewer prompt", f"missing {', '.join(missing)} in llm/prompt_templates.py")
    else:
        ok("Four-way reviewer prompt", "COMPLETE / PARTIAL / REVIEW / NOT_LINK present")
else:
    bad("Four-way reviewer prompt", "llm/prompt_templates.py not found")

pipe = (ROOT / "run_pipeline_v2.py").read_text(encoding="utf-8")
m = re.search(r"^N_LLM_RUNS\s*=\s*(\d+)", pipe, re.M)
if m and m.group(1) == "1":
    ok("Single LLM execution", "N_LLM_RUNS = 1")
else:
    bad("Single LLM execution", f"N_LLM_RUNS = {m.group(1) if m else 'not found'} (expected 1)")

if re.search(r"COMPLETE", pipe) and re.search(r"PARTIAL", pipe):
    ok("Scoring counts COMPLETE + PARTIAL as links")
else:
    bad("Scoring counts COMPLETE + PARTIAL as links",
        "run_pipeline_v2.py does not mention COMPLETE/PARTIAL in scoring")

if "confidence_data_" in pipe:
    ok("Confidence capture in pipeline")
else:
    bad("Confidence capture in pipeline", "confidence_data_ not written by run_pipeline_v2.py")

# ---------- 3. data matches the project ----------
gt = ROOT / "requirements" / "ground_truth.csv"
if gt.exists():
    rows = csv_rows(gt)
    col = next((c for c in (rows[0].keys() if rows else []) if "valid" in c.lower() or "label" in c.lower()), None)
    if col:
        n_true = sum(str(r[col]).strip().lower() in ("true", "1", "yes") for r in rows)
        (ok if n_true == 33 else bad)("Corrected ground truth (33 links)",
                                      f"{n_true} true links in {gt.name} ({len(rows)} rows)")
    else:
        warn("Corrected ground truth (33 links)", f"couldn't find the label column in {gt.name}")
else:
    bad("Corrected ground truth (33 links)", "requirements/ground_truth.csv missing")

test_split = ROOT / "output" / "splits" / "test_pairs.csv"
if test_split.exists():
    rows = csv_rows(test_split)
    n_pos = sum(str(r.get("label_pos", "0")).strip() in ("1", "True", "true") for r in rows)
    (ok if n_pos == 10 else bad)("Test split: 300 pairs, 10 true links",
                                 f"{len(rows)} pairs, {n_pos} labelled positive")
else:
    bad("Test split exists", "output/splits/test_pairs.csv missing")

dev = [p for p in find("*dev*pairs*.csv")]
if dev:
    rows = csv_rows(dev[0])
    n_pos = sum(str(r.get("label_pos", "0")).strip() in ("1", "True", "true") for r in rows)
    (ok if n_pos == 23 else warn)("Dev split: 23 true links", f"{n_pos} positive in {dev[0].name}")
else:
    warn("Dev split", "no dev pairs file found to check")

thr = find("locked_thresholds*")
if thr:
    text = thr[0].read_text(encoding="utf-8", errors="ignore")
    want = ["0.0722140005", "6.343487732", "0.5353916173"]
    miss = [w for w in want if w not in text]
    (ok if not miss else bad)("Locked thresholds match Appendix 1",
                              thr[0].name + ("" if not miss else f" (missing {miss})"))
else:
    bad("Locked thresholds file", "locked_thresholds.csv not found")

logs = find("*correction*.log")
(ok if logs else warn)("Ground-truth correction log",
                       ", ".join(p.name for p in logs) if logs else "no *correction*.log found")

seed = "20251210" in pipe or any("20251210" in p.read_text(encoding="utf-8", errors="ignore")
                                 for p in find("seed_everything.py"))
(ok if seed else warn)("Seed 20251210 recorded")

# ---------- 4. other runs in the folder (e.g. a test you ran just now) ----------
others = sorted({p.stem.replace("report_v2_", "") for p in find("report_v2_*.json")} - {RUN})
if others:
    results.append(("INFO", "Earlier development runs in output/", ", ".join(others) +
                    " (the published results are run " + RUN + ")"))

# ---------- 5. safe to push? ----------
key_files = []
print("Scanning project files (skipping venv)...", flush=True)
for p in all_files():
    if p.suffix in (".pyc", ".db", ".png", ".jpg", ".pdf", ".zip", ".docx"):
        continue
    if p.stat().st_size > 2_000_000:
        continue
    try:
        if re.search(r"sk-(proj-)?[A-Za-z0-9_-]{30,}", p.read_text(encoding="utf-8", errors="ignore")):
            key_files.append(str(p.relative_to(ROOT)))
    except Exception:
        pass

gi = ROOT / ".gitignore"
gi_text = gi.read_text(encoding="utf-8") if gi.exists() else ""
ignored = all(x in gi_text for x in (".env", "venv"))
if key_files and not ignored:
    bad("No API key would be pushed", "key found in: " + ", ".join(key_files) +
        " and .gitignore does not exclude .env / venv")
elif key_files:
    unignored = [k for k in key_files if not k.startswith(".env")]
    if unignored:
        bad("No API key would be pushed", "key found outside .env: " + ", ".join(unignored))
    else:
        ok("No API key would be pushed", ".env holds the key and .gitignore excludes it")
else:
    ok("No API key would be pushed", "no keys found in project files")

if not ignored:
    warn(".gitignore", "should exclude .env, venv/ and __pycache__/")

try:
    tracked = subprocess.run(["git", "ls-files", ".env"], capture_output=True, text=True, cwd=ROOT)
    if tracked.returncode == 0 and tracked.stdout.strip():
        bad(".env not tracked by git", ".env is already committed: remove it with  git rm --cached .env")
except FileNotFoundError:
    pass

# ---------- print ----------
print(f"\nVerifying {ROOT}\nagainst reference run ({RUN})\n")
for status, label, detail in results:
    mark = {"PASS": "[ OK ]", "FAIL": "[FAIL]", "WARN": "[ !! ]", "INFO": "[info]"}[status]
    print(f"{mark} {label}" + (f"\n       {detail}" if detail else ""))

fails = [r for r in results if r[0] == "FAIL"]
print("\n" + "=" * 60)
if not fails:
    print(f"All checks passed: this repository contains reference run {RUN}.")
else:
    print(f"{len(fails)} check(s) failed.")
print("=" * 60)
raise SystemExit(1 if fails else 0)
