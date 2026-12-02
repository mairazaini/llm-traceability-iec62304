#!/usr/bin/env python3
"""Inspect the one true link the new prompt still rejected: DSFT-035 <-> test_measurement_tool_distance.
Shows the requirement, the test summary, the actual test source GPT sees, and GPT's full reasoning."""
import pandas as pd, os, re, sys
sys.path.insert(0, os.getcwd())
from llm.ast_parser import parse_test_file
from llm.llm_client import ask_gpt4o_pass2

REQ_ID = "DSFT-035"
# find the test name from the confidence CSV row (robust to truncation)
import glob
conf = pd.read_csv(sorted(glob.glob("output/confidence_data_*.csv"), key=os.path.getmtime)[-1])
row = conf[(conf.req_id==REQ_ID) & (conf.truth==1)]
if row.empty:
    print(f"No true-link row for {REQ_ID} in confidence CSV"); sys.exit(1)
TEST_NAME = row.iloc[0]["test_name"]

reqs = pd.read_csv("requirements/requirements.csv").to_dict("records")
req = [r for r in reqs if r["req_id"]==REQ_ID][0]

TEST_FILE="codebase/test_xray_safety.py"
tests = parse_test_file(TEST_FILE)
test = [t for t in tests if t["test_name"]==TEST_NAME][0]
src_lines = open(TEST_FILE).read().splitlines()
start=None
for i,ln in enumerate(src_lines):
    if re.match(rf"\s*def {re.escape(TEST_NAME)}\s*\(", ln): start=i; break
body=[]
if start is not None:
    body=[src_lines[start]]
    for ln in src_lines[start+1:]:
        if ln.strip() and not ln.startswith((" ","\t")): break
        body.append(ln)
source="\n".join(body) if body else "(source not found)"

print("="*80)
print(f"REQUIREMENT {REQ_ID}  (Class {req['risk_class']})")
print("="*80)
print(req["description"]); print()
print("="*80)
print(f"TEST: {TEST_NAME}")
print("="*80)
print("SUMMARY the model sees:"); print(" ", test.get("summary","")); print()
print("SOURCE the model sees:"); print(source); print()

PROMPT = """You are an IEC 62304 traceability analyst for medical device software.

A traceability LINK exists whenever a unit test exercises behaviour described by a
requirement, INCLUDING when the test covers only PART of the requirement.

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
- COMPLETE / PARTIAL / NOT_LINK / REVIEW

Respond:
VERDICT: [...]
CONFIDENCE: [0-100]
RATIONALE: [explain in detail WHY]
COVERAGE_TYPE: [complete / partial / none]"""

res = ask_gpt4o_pass2(PROMPT.format(
    req_id=req["req_id"], risk_class=req["risk_class"], requirement=req["description"],
    test_name=TEST_NAME, test_summary=test.get("summary",""), test_source=source))
print("="*80); print("GPT-4o VERDICT + REASONING"); print("="*80)
for k,v in res.items(): print(f"{k:>14}: {v}")
print()
print("="*80); print("READ THIS"); print("="*80)
print("If the rationale is reasonable -> this may be a genuinely weak/mislabelled link,")
print("fine to leave as one honest miss. If GPT misread the test -> the SOURCE slice or")
print("summary is the issue, not the prompt.")
