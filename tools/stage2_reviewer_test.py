#!/usr/bin/env python3
"""
STAGE 2 — Test an improved reviewer prompt on the exact pairs GPT got wrong.

Loads the true links that GPT wrongly rejected (truth=1, predicted_link=0) plus a
few true negatives as a safety check, then runs a NEW four-way-verdict prompt on
each and compares old vs new. ~30 seconds, ~15 GPT calls. No full pipeline run.

Verdict mapping for scoring:
  COMPLETE / PARTIAL -> counts as LINK (positive)
  NOT_LINK / REVIEW  -> counts as non-link (negative)
"""
import pandas as pd, glob, os, sys, re

sys.path.insert(0, os.getcwd())
from llm.ast_parser import parse_test_file
from llm.llm_client import ask_gpt4o_pass2

# ---------- load requirements ----------
reqs = pd.read_csv("requirements/requirements.csv").to_dict("records")
req_by_id = {r["req_id"]: r for r in reqs}

# ---------- load tests (summary + source) ----------
TEST_FILE = "codebase/test_xray_safety.py"
tests = parse_test_file(TEST_FILE)
test_by_name = {t["test_name"]: t for t in tests}
full_source = open(TEST_FILE).read()

def get_source(test_name):
    # simple function-body slice; falls back to whole file
    lines = full_source.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if re.match(rf"\s*def {re.escape(test_name)}\s*\(", ln):
            start = i; break
    if start is None:
        return test_by_name.get(test_name, {}).get("summary", "")
    body = [lines[start]]
    for ln in lines[start+1:]:
        if ln.strip() and not ln.startswith((" ", "\t")):
            break
        body.append(ln)
    return "\n".join(body)

# ---------- the NEW four-way-verdict prompt ----------
NEW_PROMPT = """You are an IEC 62304 traceability analyst for medical device software.

A traceability LINK exists whenever a unit test exercises behaviour described by a
requirement, INCLUDING when the test covers only PART of the requirement. Real
requirements are usually verified by several tests working together, so a single
test almost never covers a whole requirement on its own. Do not demand full
coverage. Judge only whether this test checks behaviour the requirement describes.

Safety Requirement:
ID: {req_id}
Risk Class: {risk_class}
Description: "{requirement}"

Unit Test:
Name: {test_name}
Summary: {test_summary}
Full source:
```python
{test_source}
```

Choose exactly one verdict:
- COMPLETE  : the test fully verifies the requirement
- PARTIAL   : the test verifies part of the requirement, or one of its conditions
- NOT_LINK  : the test is unrelated to the requirement
- REVIEW    : genuinely ambiguous; a human should decide

Respond in exactly this format:
VERDICT: [COMPLETE / PARTIAL / NOT_LINK / REVIEW]
CONFIDENCE: [0-100]
RATIONALE: [one or two sentences]
COVERAGE_TYPE: [complete / partial / none]"""

def new_is_link(verdict):
    return verdict.strip().upper() in ("COMPLETE", "PARTIAL", "LINK")

# ---------- pick the pairs to test ----------
csvs = sorted(glob.glob("output/confidence_data_*.csv"), key=os.path.getmtime)
conf = pd.read_csv(csvs[-1])
run_id = csvs[-1].split("confidence_data_")[1].replace(".csv", "")

# the failures: true links GPT rejected
missed = conf[(conf["truth"] == 1) & (conf["predicted_link"] == 0)].copy()
# safety check: true negatives GPT correctly rejected (sample up to 6)
negs = conf[(conf["truth"] == 0) & (conf["predicted_link"] == 0)].copy().head(6)

print(f"Loaded shortlist run {run_id}")
print(f"Testing {len(missed)} wrongly-rejected true links + {len(negs)} true-negative controls\n")

def run_pair(row):
    req = req_by_id[row["req_id"]]
    prompt = NEW_PROMPT.format(
        req_id=req["req_id"], risk_class=req["risk_class"],
        requirement=req["description"], test_name=row["test_name"],
        test_summary=test_by_name.get(row["test_name"], {}).get("summary", ""),
        test_source=get_source(row["test_name"]),
    )
    return ask_gpt4o_pass2(prompt)

print("="*94)
print("PART A — the 8 true links GPT previously REJECTED (want: NEW verdict = LINK/PARTIAL)")
print("="*94)
print(f"{'class':<6}{'req_id':<10}{'test_name':<34}{'OLD':<10}{'NEW verdict':<12}{'fixed?'}")
recovered = 0
for _, row in missed.iterrows():
    res = run_pair(row)
    v = res["verdict"]
    fixed = new_is_link(v)
    recovered += fixed
    print(f"{row['risk_class']:<6}{row['req_id']:<10}{row['test_name'][:32]:<34}{'NOT_LINK':<10}{v:<12}{'YES' if fixed else 'no'}")

print()
print("="*94)
print("PART B — true-negative controls (want: NEW verdict = NOT_LINK, i.e. NOT flipped)")
print("="*94)
print(f"{'class':<6}{'req_id':<10}{'test_name':<34}{'OLD':<10}{'NEW verdict':<12}{'ok?'}")
false_pos = 0
for _, row in negs.iterrows():
    res = run_pair(row)
    v = res["verdict"]
    flipped = new_is_link(v)
    false_pos += flipped
    print(f"{row['risk_class']:<6}{row['req_id']:<10}{row['test_name'][:32]:<34}{'NOT_LINK':<10}{v:<12}{'BAD-flip' if flipped else 'ok'}")

print()
print("="*94)
print("VERDICT ON THE FIX")
print("="*94)
print(f"True links recovered : {recovered} / {len(missed)}")
print(f"False positives added: {false_pos} / {len(negs)} controls")
if recovered >= max(1, len(missed)//2) and false_pos == 0:
    print("\n=> STRONG SIGNAL: the new prompt recovers real links without breaking negatives.")
    print("   Worth a full run with this prompt.")
elif recovered > 0 and false_pos <= 1:
    print("\n=> PROMISING: clear recovery, minimal leakage. Worth refining then a full run.")
elif recovered == 0:
    print("\n=> NO IMPROVEMENT from the prompt alone. The rejections may be about test SOURCE")
    print("   content, not coverage strictness. Next step: inspect what GPT sees per pair.")
else:
    print("\n=> MIXED: recovery comes with too many false positives. Tighten the PARTIAL rule.")
print(f"\n(run id: {run_id})")
