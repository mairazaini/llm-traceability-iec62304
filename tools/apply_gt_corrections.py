#!/usr/bin/env python3
"""
STEP 1 — Apply ground-truth corrections (transparent + logged + reversible).

Removes two spurious true links identified by a consistent semantic-validity
review (a test is a link only if it exercises behaviour the requirement
describes; lexical overlap alone is not enough):

  DSFT-035 <-> test_measurement_tool_distance_accuracy
      requirement = display progress indicators; test = measurement accuracy. Unrelated.
  DSFT-003 <-> test_error_notification_display
      requirement (Class C) = detect sensor/hardware fault and enter safe state;
      test = generic error-notification display. Notification alone does not verify
      fault detection or the safe-state interlock. Same test is validly linked to
      DSFT-018 (Class A error display), which is where it belongs.

Flips label_pos 1 -> 0 for these pairs in every split file that contains them.
Backs up each file first. Writes a correction log.
"""
import pandas as pd, os, glob, shutil, datetime

CORRECTIONS = [
    ("DSFT-035", "test_measurement_tool_distance_accuracy"),
    ("DSFT-003", "test_error_notification_display"),
]

# candidate files that may carry labels
paths = []
for p in ["data/ground_truth.csv","ground_truth.csv",
          "output/splits/test_pairs.csv","output/splits/dev_pairs.csv",
          "output/splits/train_pairs.csv"]:
    if os.path.exists(p): paths.append(p)

log = []
stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
log.append(f"Ground-truth correction log — {stamp}")
log.append("Rule: a labelled true link is kept only if the test exercises behaviour the")
log.append("requirement describes; lexical overlap alone is insufficient. Same rule applied")
log.append("to all labelled positives. Two pairs failed the rule and are set to label_pos=0.")
log.append("")

total_flips = 0
for path in paths:
    df = pd.read_csv(path)
    if "label_pos" not in df.columns:
        continue
    flips_here = 0
    for rid, tname in CORRECTIONS:
        mask = (df["req_id"]==rid) & (df["test_name"]==tname) & (df["label_pos"]==1)
        n = int(mask.sum())
        if n:
            df.loc[mask, "label_pos"] = 0
            flips_here += n
            log.append(f"{path}: {rid} <-> {tname}  label_pos 1 -> 0  ({n} row)")
    if flips_here:
        shutil.copy(path, path + ".precorrection")
        df.to_csv(path, index=False)
        total_flips += flips_here
        print(f"Updated {path}: {flips_here} label(s) flipped (backup: {path}.precorrection)")
    else:
        print(f"No target labels in {path} (nothing to change)")

log.append("")
log.append(f"Total labels corrected: {total_flips}")
open("ground_truth_corrections.log","w").write("\n".join(log))
print()
print(f"Total labels corrected: {total_flips}")
print("Correction log written to ground_truth_corrections.log")
print()
# report resulting true-link counts per split
for path in paths:
    df = pd.read_csv(path)
    if "label_pos" in df.columns:
        pos = int(df["label_pos"].sum())
        by = df[df.label_pos==1].groupby("risk_class").size().to_dict() if "risk_class" in df.columns else {}
        print(f"{path}: {pos} true links remaining {by}")
