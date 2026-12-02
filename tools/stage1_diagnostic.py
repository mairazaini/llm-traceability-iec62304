#!/usr/bin/env python3
"""
STAGE 1 DIAGNOSTIC — where did recall die?

Cross-references the pairs that survived Mistral's Pass 1 (captured in the
confidence CSV) against the known true links, split by IEC 62304 risk class.

Answers one question:
  - If true links are MISSING from the shortlist  -> Pass 1 (Mistral filter) is the problem
                                                     -> hybrid retrieval will help.
  - If true links ARE in the shortlist but got NOT_LINK -> Pass 2 (GPT prompt) is the problem
                                                     -> hybrid retrieval will NOT help; fix the reviewer instead.
No model calls. Runs in seconds.
"""
import pandas as pd, glob, os, sys

# --- locate the newest confidence CSV (the shortlist Mistral produced) ---
csvs = sorted(glob.glob("output/confidence_data_*.csv"), key=os.path.getmtime)
if not csvs:
    print("ERROR: no output/confidence_data_*.csv found. Run the pipeline with capture first.")
    sys.exit(1)
conf_path = csvs[-1]
conf = pd.read_csv(conf_path)
run_id = conf_path.split("confidence_data_")[1].replace(".csv","")
print(f"Using shortlist from: {conf_path}  ({len(conf)} shortlisted pairs)\n")

# --- ground truth: all test pairs with their true labels ---
tp = pd.read_csv("output/splits/test_pairs.csv")
true = tp[tp["label_pos"] == 1].copy()
true_keys = set(zip(true["req_id"], true["test_name"]))
print(f"True links in TEST set: {len(true_keys)}")
print("By class:", true.groupby("risk_class").size().to_dict(), "\n")

# --- which true links survived into the shortlist? ---
short_keys = set(zip(conf["req_id"], conf["test_name"]))
recovered = true_keys & short_keys
missed    = true_keys - short_keys

# per-class breakdown
rows = []
for cls in ["A","B","C"]:
    cls_true = {(r,t) for (r,t) in true_keys
                if not true[(true.req_id==r)&(true.test_name==t)&(true.risk_class==cls)].empty}
    cls_rec = cls_true & short_keys
    n = len(cls_true)
    rows.append((cls, n, len(cls_rec), (len(cls_rec)/n if n else float('nan'))))

print("="*60)
print("SHORTLIST RECALL  (did true links survive Pass 1?)")
print("="*60)
print(f"{'Class':<7}{'true':<7}{'in shortlist':<14}{'recall':<8}")
for cls,n,rec,r in rows:
    rr = f"{r:.2f}" if n else "n/a"
    print(f"{cls:<7}{n:<7}{rec:<14}{rr:<8}")
overall = len(recovered)/len(true_keys) if true_keys else float('nan')
print("-"*60)
print(f"{'ALL':<7}{len(true_keys):<7}{len(recovered):<14}{overall:.2f}")
print()

# --- of the survivors, how many did GPT then correctly call LINK? ---
if "truth" in conf.columns and "predicted_link" in conf.columns:
    surv = conf[conf.apply(lambda x: (x.req_id,x.test_name) in true_keys, axis=1)]
    gpt_kept = int(surv["predicted_link"].sum())
    print("="*60)
    print("PASS 2 BEHAVIOUR  (of true links that survived, how many did GPT accept?)")
    print("="*60)
    print(f"True links that reached GPT (Pass 2): {len(surv)}")
    print(f"  GPT said LINK      : {gpt_kept}")
    print(f"  GPT said NOT_LINK  : {len(surv)-gpt_kept}  <- these are Pass-2 losses")
    print()

print("="*60)
print("DIAGNOSIS")
print("="*60)
if missed:
    print(f"* {len(missed)} true link(s) NEVER reached GPT — lost in Pass 1 (Mistral filter).")
    print("  -> Hybrid retrieval SHOULD help: broadening the shortlist recovers these.")
    print("  Missed true links:")
    for r,t in sorted(missed):
        cls = true[(true.req_id==r)&(true.test_name==t)]["risk_class"].iloc[0]
        print(f"     [{cls}] {r}  <->  {t}")
else:
    print("* All true links survived Pass 1. Hybrid retrieval would NOT add recall;")
    print("  the losses are in Pass 2 (the GPT reviewer). Fix the reviewer, not retrieval.")
print()
print(f"(run id: {run_id})")
