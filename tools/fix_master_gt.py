#!/usr/bin/env python3
"""
Correct the MASTER ground-truth file requirements/ground_truth.csv — the file the
pipeline actually scores against (load_ground_truth on line 209).

Sets link_valid TRUE -> FALSE for the two spurious links identified by the
semantic-validity review (same rule applied to all labelled positives; lexical
overlap alone is not a link):

  DSFT-035 <-> test_measurement_tool_distance_accuracy
  DSFT-003 <-> test_error_notification_display

Backs up first, logs the change, reports before/after TRUE counts.
"""
import pandas as pd, shutil, os

PATH = "requirements/ground_truth.csv"
df = pd.read_csv(PATH)

# normalise the truthy column to compare
truthy = df["link_valid"].astype(str).str.upper().isin(["TRUE","1","YES"])
before = int(truthy.sum())
print(f"Master ground truth: {len(df)} pairs, {before} TRUE links before correction")

CORR = [
    ("DSFT-035", "test_measurement_tool_distance_accuracy"),
    ("DSFT-003", "test_error_notification_display"),
]

shutil.copy(PATH, PATH + ".precorrection")
log = ["Master ground-truth correction (requirements/ground_truth.csv)",
       "Rule: a pair is a valid link only if the test exercises behaviour the requirement",
       "describes; lexical overlap alone is insufficient. Same rule applied to all positives.",
       ""]
flips = 0
for rid, tn in CORR:
    mask = (df["req_id"]==rid) & (df["test_name"]==tn)
    cur = df.loc[mask, "link_valid"]
    if not cur.empty:
        was = str(cur.iloc[0])
        df.loc[mask, "link_valid"] = "FALSE"
        flips += 1
        log.append(f"{rid} <-> {tn}: link_valid {was} -> FALSE")
        print(f"  corrected {rid} <-> {tn}: {was} -> FALSE")
    else:
        print(f"  WARNING: {rid} <-> {tn} not found in master file")

df.to_csv(PATH, index=False)
after = int(df["link_valid"].astype(str).str.upper().isin(["TRUE","1","YES"]).sum())
log.append("")
log.append(f"TRUE links: {before} -> {after}  ({flips} corrected)")
open("master_gt_corrections.log","w").write("\n".join(log))

print(f"\nAfter correction: {after} TRUE links  (was {before})")
print(f"Backup: {PATH}.precorrection")
print("Log: master_gt_corrections.log")
