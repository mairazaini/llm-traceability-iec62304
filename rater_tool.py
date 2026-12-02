"""
human_baseline/rater_tool.py
─────────────────────────────────────────────────────────────────────────────
Terminal-based labelling tool for additional human raters.

PURPOSE
-------
The v1 ground truth was constructed by a single rater (the project author).
Single-rater ground truth in a closed-loop project where the same person
wrote the requirements, wrote the tests, AND judged the linkages is the
strongest single bias risk in the entire study. A reviewer will name
this within minutes.

The v2 protocol mitigates this by recruiting two additional raters and
computing inter-rater agreement on a stratified random sample of pairs.
This script is the labelling instrument they will use.

PROTOCOL FOR THE PROJECT AUTHOR
------------------------------
1. Recruit two raters. They should be software engineers, not necessarily
   IEC 62304 experts. The task does not require regulatory knowledge —
   it requires the ability to read a Python test and judge whether it
   verifies a stated requirement.
2. Run `python human_baseline/sample_pairs.py` to generate the 150-pair
   stratified sample. This is the SAMPLE, not the full evaluation set.
3. Give each rater a copy of the project, their own rater ID, and this
   script. They label independently. No communication during labelling.
4. After all three rater files exist (rater_1.csv, rater_2.csv,
   rater_3.csv — where rater_1 is the project author's original labels
   restricted to the sampled pairs), run `python human_baseline/kappa.py`
   to compute Fleiss' kappa.
5. Report kappa alongside the results. Above 0.7 is publishable. 0.6–0.7 is
   defensible with discussion. Below 0.6 indicates the ground truth needs
   adjudication — convene the raters to resolve disagreements and rebuild
   the ground truth from the adjudicated labels.

DESIGN CHOICES
--------------
* Terminal interface, not GUI: zero installation overhead for raters.
* Labels are saved after EVERY answer (atomic CSV append) so a crashed
  session never loses work.
* The script never shows the rater what the project author labelled.
  Anchoring on existing labels would destroy independence.
* Pair order is shuffled per rater (with their own RNG seed derived from
  rater_id) to prevent ordering effects across raters seeing the same
  early-fatigue pairs.
"""

from __future__ import annotations
import csv
import sys
import random
from pathlib import Path
from datetime import datetime


# ── helpers ───────────────────────────────────────────────────────────────

def _load_pairs_to_label(sample_csv: str) -> list[dict]:
    with open(sample_csv, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_requirement_text(req_id: str) -> tuple[str, str]:
    with open("requirements/requirements.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["req_id"] == req_id:
                return row["description"], row["risk_class"]
    return "(requirement not found)", "?"


def _load_test_source(test_name: str) -> str:
    """Return the source code of the named test function from the test file."""
    import ast
    src = Path("codebase/test_xray_safety.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == test_name:
            start = node.lineno - 1
            end = node.end_lineno
            return "\n".join(src.splitlines()[start:end])
    return "(test source not found)"


def _already_labelled(out_path: Path) -> set:
    """Return set of (req_id, test_name) pairs already in the rater's file."""
    done = set()
    if out_path.exists():
        with open(out_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["req_id"], row["test_name"]))
    return done


def _append_label(out_path: Path, row: dict) -> None:
    """Atomic append. File is created with header on first write."""
    new_file = not out_path.exists()
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ── main labelling loop ───────────────────────────────────────────────────

def label_session(rater_id: str, sample_csv: str = "output/human_baseline/sample_150.csv"):
    """
    Interactive labelling session.

    Each pair is displayed with:
        - the requirement text and risk class
        - the test function source code

    The rater answers:
        1 = TEST VERIFIES THE REQUIREMENT (LINK)
        0 = TEST DOES NOT VERIFY THE REQUIREMENT (NOT_LINK)
        u = UNCERTAIN (will be excluded from kappa calculation; report
            separately as ambiguity rate)
        q = quit and resume later

    Labels are saved to output/human_baseline/rater_<id>.csv
    """
    out_dir = Path("output/human_baseline")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"rater_{rater_id}.csv"

    pairs = _load_pairs_to_label(sample_csv)

    # Shuffle order per-rater to prevent ordering effects across raters
    rng = random.Random(hash(rater_id) & 0xFFFFFFFF)
    rng.shuffle(pairs)

    done = _already_labelled(out_path)
    todo = [p for p in pairs if (p["req_id"], p["test_name"]) not in done]

    print(f"\n[rater_tool] Welcome, rater {rater_id}.")
    print(f"  {len(done)} pairs already labelled.")
    print(f"  {len(todo)} pairs remaining.\n")

    for i, pair in enumerate(todo, start=1):
        req_id, test_name = pair["req_id"], pair["test_name"]
        req_text, risk_class = _load_requirement_text(req_id)
        test_src = _load_test_source(test_name)

        print("\n" + "═" * 78)
        print(f" Pair {i}/{len(todo)}   ({req_id}  ×  {test_name})")
        print("═" * 78)
        print(f"\nREQUIREMENT [{req_id} | Class {risk_class}]:")
        print(f"  {req_text}\n")
        print(f"TEST FUNCTION [{test_name}]:")
        print(test_src)
        print()

        while True:
            ans = input("  Does this test verify the requirement?  [1=yes / 0=no / u=uncertain / q=quit] > ").strip().lower()
            if ans in ("1", "0", "u", "q"):
                break
            print("  Invalid input. Please enter 1, 0, u, or q.")

        if ans == "q":
            print(f"\n[rater_tool] Session ended. Progress saved.")
            return

        label_map = {"1": "TRUE", "0": "FALSE", "u": "UNCERTAIN"}
        _append_label(out_path, {
            "rater_id":  rater_id,
            "req_id":    req_id,
            "test_name": test_name,
            "label":     label_map[ans],
            "timestamp": datetime.utcnow().isoformat(),
        })

    print(f"\n[rater_tool] All pairs labelled. File: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python human_baseline/rater_tool.py <rater_id>")
        print("  Example: python human_baseline/rater_tool.py rater_2")
        sys.exit(1)
    label_session(rater_id=sys.argv[1])
