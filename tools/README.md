# tools/

Scripts used during development. Run them from the repository root, for example `python3 tools/verify_results.py`.

| Script | What it does | API calls |
|---|---|---|
| `verify_results.py` | Checks the repo contains reference run 96101029 (numbers, prompt, labels, split, thresholds) | none |
| `stage1_diagnostic.py` | Measures how many true links survive Pass 1 vs. are rejected in Pass 2: the diagnostic that located the bottleneck | none |
| `stage2_reviewer_test.py` | Tests a reviewer prompt on the previously rejected true links plus true-negative controls | ~14 GPT-4o calls |
| `inspect_holdout.py` | Shows what GPT-4o sees and answers for a single requirement–test pair | 1 GPT-4o call |
| `validate_ground_truth.py` | Lists every labelled link beside its requirement and test for manual review; writes `ground_truth_review.txt` | none |
| `build_real_calib.py` | Plots accuracy by confidence band from `output/confidence_data_96101029.csv` | none |
| `apply_gt_corrections.py`, `fix_master_gt.py` | Record of the two ground-truth corrections. **Already applied; don't re-run**, it would overwrite the correction logs | none |
