# Risk-aware LLM traceability for medical device software

**An LLM pipeline that links IEC 62304 safety requirements to the unit tests that verify them, and sends every uncertain or safety-critical link to a human instead of approving it.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Standard](https://img.shields.io/badge/standard-IEC%2062304-0A7B83)
![Reviewer](https://img.shields.io/badge/reviewer-GPT--4o-412991)
![Filter](https://img.shields.io/badge/filter-Mistral%207B%20via%20Ollama-FF7000)

| Recall on held-out tests | Precision | F1 | Class C (safety-critical) links auto-approved |
|:---:|:---:|:---:|:---:|
| **1.00** (10 / 10) | 0.769 | 0.870 | **0**: all 5 sent to human review |

Medical device software must keep a documented trail from every safety requirement to the tests that verify it. Teams maintain that trail by hand, and it drifts as the code changes. Fully automating it isn't acceptable in an audited, safety-critical process, so this project uses an LLM to *propose* links, explain each one, and hand the risky ones back to an engineer.

---

## How it works

```mermaid
flowchart LR
    A["1,000 requirement–test pairs"] --> B["Pass 1 · Mistral 7B (local)<br/>scores each pair, keeps likely links"]
    B --> C["Pass 2 · GPT-4o<br/>verdict + confidence + rationale"]
    C --> D{"Class C requirement,<br/>or verdict PARTIAL / REVIEW?"}
    D -- yes --> E["Human review"]
    D -- "no, COMPLETE" --> F["Accepted"]
    D -- "no, NOT_LINK" --> G["Rejected"]
```

- **Pass 1** runs locally through Ollama, so the bulk of project artefacts never leaves the machine, and only 63 of 300 test pairs reach the paid API.
- **Pass 2** reads the requirement, the test's AST-derived summary and its full source, then returns one of four verdicts: `COMPLETE`, `PARTIAL`, `REVIEW` or `NOT_LINK`.
- **Review policy:** the pipeline produces the verdicts, and the policy decides what a human must check. Every Class C (death or serious injury) requirement goes to a human regardless of confidence. Per-pair verdicts and confidence scores are saved in `output/confidence_data_<run_id>.csv`.

## Results

Reference run `96101029`, held-out test split of 300 pairs (10 true links). Baseline thresholds were tuned on the development split only and locked before testing.

| Method | Precision | Recall | F1 |
|---|:---:|:---:|:---:|
| SBERT | 1.000 | 0.900 | **0.947** |
| TF-IDF | 0.833 | 1.000 | 0.909 |
| **Two-pass LLM (this project)** | 0.769 | **1.000** | 0.870 |
| BM25 | 0.714 | 1.000 | 0.833 |
| *First prototype (binary reviewer)* | *0.50* | *0.20* | *0.286* |

By safety class, the pipeline scores F1 1.00 on Classes A and B. On Class C it finds both true links but also flags three false ones (precision 0.40), so all five go to a reviewer.

**The honest reading:** the LLM doesn't beat SBERT on F1, and with only 10 test positives the confidence intervals overlap (LLM precision ≈ [0.50, 0.92]). What it adds is a readable verdict and rationale for every link, plus a policy that never auto-approves a safety-critical one.

## Engineering decisions

1. **Diagnose before rebuilding.** The first prototype scored F1 0.286. Measuring each pass separately showed that Pass 1 kept 10 of 11 true links, but the binary GPT-4o reviewer rejected 8 of the 10 it saw. Rebuilding retrieval would not have helped, so I redesigned only the reviewer.
2. **Test the fix on the failures first.** The four-verdict, coverage-aware prompt was checked on 14 pairs before a two-hour full run: it recovered 7 of the 8 wrongly rejected links and flipped 0 of 6 true negatives.
3. **Audit the labels with a written rule.** A semantic-validity review removed two spurious ground-truth links. One removal raised the score and one lowered it, and both are logged.
4. **No tuning on the test set.** Baseline thresholds come from the development split and are stored in `locked_thresholds.csv`.

## Run it

**Check the reported numbers in seconds** (no API calls, no cost):

```bash
python3 tools/verify_results.py
```

**Reproduce the full run.** You'll need Python 3.12, [Ollama](https://ollama.com) and an OpenAI API key. Pass 1 takes about two hours on a laptop CPU.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ollama pull mistral
cp .env.example .env          # then add your OpenAI key
python3 run_pipeline_v2.py    # writes output/report_v2_<run_id>.json
```

## Repository layout

```
run_pipeline_v2.py    end-to-end run: split → baselines → Pass 1 → Pass 2 → metrics → report
llm/                  prompts (prompt_templates.py), GPT-4o and Ollama client, AST test summariser
baselines/            TF-IDF and SBERT baselines (BM25 in bm25_baseline.py)
threshold_tuner.py    tunes baseline thresholds on the development split only
requirements/         synthetic requirements and the corrected ground truth (33 links)
codebase/             synthetic dental-imaging unit tests
output/               reports, per-pair reviewer output, splits, locked thresholds
tools/                diagnostics and the verification script used during development
```

Also at the top level: `robust_metrics.py` (bootstrap intervals and significance tests used by the pipeline), `adversarial_renaming.py` (a memorisation check that was prepared but not completed), and `kappa.py`, `rater_tool.py`, `sample_pairs.py` (tooling for a multi-rater label study, not used in the reference run).

In `output/report_v2_*.json`, the LLM entry is named `llm_majority`, a leftover from an earlier multi-run design. The reference run used a single execution, so it is simply that run. Earlier development runs are kept in `output/` for transparency.

## Limitations

- **Synthetic data.** The requirements and tests were generated with an LLM-assisted script (`generate_synthetic_data.py`) and reviewed by me. Many test bodies are stubs whose names and docstrings describe the behaviour.
- **Small test split.** There are 10 true links in testing and only 2 in Class C, so the numbers are indicative, not conclusive.
- **Optimistic estimate.** The reviewer prompt was developed using pairs from an earlier test-split run, and the labels were corrected by a single author after seeing model output.
- **One run, closed model.** There is one execution at temperature 0 on `gpt-4o-2024-08-06`, so run-to-run variation wasn't measured.

## Author

**Maira Zaini** · [github.com/mairazaini](https://github.com/mairazaini)
