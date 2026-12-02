#!/usr/bin/env python3
"""
Build the calibration figure DIRECTLY from the real per-pair confidence data.
Run on your machine where output/confidence_data_96101029.csv lives.
No reconstruction — every point comes from the actual CSV rows.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np

c = pd.read_csv("output/confidence_data_96101029.csv")
# needs columns: confidence, correct  (both are in your file)
c = c.dropna(subset=["confidence", "correct"]).copy()
c["confidence"] = c["confidence"].astype(float)
c["correct"] = c["correct"].astype(int)

BLUE="#185FA5"; BLUE_FILL="#E6F1FB"; INK="#2C2C2A"; GRID="#D9D7CE"; AMBER="#854F0B"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))

# ===== Panel A: accuracy by confidence band (REAL) =====
bins   = [0,59,79,89,100]
labels = ["<60","60-79","80-89","90-100"]
c["band"] = pd.cut(c["confidence"], bins, labels=labels)
g = c.groupby("band", observed=True)["correct"].agg(["count","mean"]).reindex(labels)
present = g.dropna()
x = np.arange(len(present))
ax1.bar(x, present["mean"], width=0.62, color=BLUE_FILL, edgecolor=BLUE, linewidth=1.2, zorder=3)
ax1.plot(x, present["mean"], "o-", color=AMBER, linewidth=1.6, markersize=6, zorder=4)
for i,(idx,row) in enumerate(present.iterrows()):
    ax1.text(i, row["mean"]+0.04, f"{row['mean']*100:.0f}%", ha="center", va="bottom", fontsize=10, color=INK)
    ax1.text(i, 0.03, f"n={int(row['count'])}", ha="center", va="bottom", fontsize=8.5, color="#5F5E5A")
ax1.set_xticks(x); ax1.set_xticklabels(present.index)
ax1.set_ylim(0,1.15); ax1.set_yticks([0,.25,.5,.75,1.0]); ax1.set_yticklabels(["0%","25%","50%","75%","100%"])
ax1.set_xlabel("Model confidence band"); ax1.set_ylabel("Accuracy of predictions")
ax1.set_title("(a) Accuracy by confidence band", fontsize=11)
ax1.grid(axis="y", color=GRID, linewidth=.8, zorder=0)
for s in ["top","right"]: ax1.spines[s].set_visible(False)

# ===== Panel B: risk-coverage from REAL rows =====
d = c.sort_values("confidence")           # least confident first
n = len(d)
covs, accs = [], []
for k in range(n):                         # defer k least-confident
    ret = d.iloc[k:]
    covs.append(len(ret)/n*100)
    accs.append(ret["correct"].mean()*100)
ax2.plot(covs, accs, "-", color=BLUE, linewidth=1.8, zorder=3)
ax2.scatter([covs[0]],[accs[0]], color=BLUE, s=28, zorder=4)
ax2.set_xlabel("Coverage (% kept automatically)"); ax2.set_ylabel("Accuracy of retained predictions")
ax2.set_title("(b) Deferring low-confidence cases", fontsize=11)
ax2.set_ylim(min(accs)-2,102); ax2.set_xlim(0,105); ax2.invert_xaxis()
ax2.grid(color=GRID, linewidth=.8, zorder=0)
for s in ["top","right"]: ax2.spines[s].set_visible(False)

fig.suptitle("Confidence as a review trigger (run 96101029, corrected data)", fontsize=12, y=1.02)
fig.tight_layout()
fig.savefig("figure_calibration_REAL.png", dpi=200, bbox_inches="tight", facecolor="white")
print("Saved figure_calibration_REAL.png — computed entirely from your CSV")
print()
print("Band table (the real numbers behind panel a):")
print(present.assign(accuracy=lambda x:(x['mean']*100).round(1)).rename(columns={'count':'n'})[['n','accuracy']])
