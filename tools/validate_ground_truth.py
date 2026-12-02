#!/usr/bin/env python3
"""
GROUND-TRUTH VALIDATION — human review aid, no model calls.

Lists every labelled TRUE link (label_pos=1) across the FULL dataset with the
requirement text beside the test summary and source, so the author can spot
mislabels (like DSFT-035, where lexical overlap created a spurious link).

You (the human) make every judgement. This script only surfaces the pairs.
Output is also written to ground_truth_review.txt for offline marking.
"""
import pandas as pd, os, re, glob, sys

OUT = open("ground_truth_review.txt", "w")
def emit(s=""):
    print(s); OUT.write(s + "\n")

# --- requirements ---
reqs = pd.read_csv("requirements/requirements.csv")
req_by_id = {r["req_id"]: r for _, r in reqs.iterrows()}

# --- test summaries + source ---
sys.path.insert(0, os.getcwd())
from llm.ast_parser import parse_test_file
TEST_FILE = "codebase/test_xray_safety.py"
tests = parse_test_file(TEST_FILE)
test_by_name = {t["test_name"]: t for t in tests}
src_lines = open(TEST_FILE).read().splitlines()

def source_of(name):
    start = None
    for i, ln in enumerate(src_lines):
        if re.match(rf"\s*def {re.escape(name)}\s*\(", ln):
            start = i; break
    if start is None:
        return "(source not found)"
    body = [src_lines[start]]
    for ln in src_lines[start+1:]:
        if ln.strip() and not ln.startswith((" ", "\t")): break
        body.append(ln)
    return "\n".join(body)

# --- gather ALL true links from the full ground-truth files ---
# try full dataset first, else fall back to the split files
candidates = []
for path in ["data/ground_truth.csv", "ground_truth.csv",
             "output/splits/test_pairs.csv", "output/splits/dev_pairs.csv"]:
    if os.path.exists(path):
        df = pd.read_csv(path)
        if "label_pos" in df.columns:
            candidates.append((path, df[df["label_pos"] == 1]))

seen = set(); true_links = []
for path, df in candidates:
    for _, r in df.iterrows():
        key = (r["req_id"], r["test_name"])
        if key in seen: continue
        seen.add(key)
        true_links.append((r["req_id"], r["test_name"], r.get("risk_class", "?"), path))

emit("="*84)
emit(f"GROUND-TRUTH REVIEW — {len(true_links)} labelled TRUE links")
emit("Mark each: KEEP (valid link) or REMOVE (unrelated / mislabel)")
emit("="*84)
emit()

by_class = {"A": [], "B": [], "C": []}
for rid, tname, cls, src in true_links:
    by_class.setdefault(cls, []).append((rid, tname, src))

for cls in ["A", "B", "C"]:
    items = by_class.get(cls, [])
    emit("#"*84)
    emit(f"# CLASS {cls}  ({len(items)} true links)")
    emit("#"*84)
    for rid, tname, src in sorted(items):
        req = req_by_id.get(rid)
        rtext = req["description"] if req is not None else "(requirement not found)"
        tsum = test_by_name.get(tname, {}).get("summary", "(summary not found)")
        emit()
        emit(f"[ ] {rid}  <->  {tname}   (class {cls})")
        emit(f"    REQUIREMENT: {rtext}")
        emit(f"    TEST SUMMARY: {tsum}")
        emit(f"    TEST SOURCE:")
        for ln in source_of(tname).splitlines():
            emit(f"        {ln}")
        # cheap lexical-overlap hint (NOT a decision, just a flag to look closer)
        rwords = set(re.findall(r"[a-z]{4,}", rtext.lower()))
        twords = set(re.findall(r"[a-z]{4,}", (tsum + " " + tname).lower()))
        shared = rwords & twords
        emit(f"    (shared keywords: {sorted(shared) if shared else 'NONE — inspect closely'})")
    emit()

emit("="*84)
emit("HOW TO USE")
emit("="*84)
emit("Read each REQUIREMENT vs TEST. If the test genuinely exercises behaviour the")
emit("requirement describes (even partially), it's a valid KEEP. If they only share a")
emit("word but mean different things (like DSFT-035: 'measurement accuracy' vs 'progress")
emit("indicator display'), mark REMOVE. Apply the SAME standard to every pair.")
emit("Full list saved to ground_truth_review.txt")
OUT.close()
