# Makefile — v2 pipeline targets
#
# Use `make -j 1` (single-threaded) to preserve deterministic ordering.

.PHONY: install seed split tune pipeline_v2 ablation_renamed sample_human kappa clean_v2 verify_reproducibility

install:
	pip install -r requirements.txt

seed:
	python seed_everything.py

split:
	python stratified_split.py

tune:
	python threshold_tuner.py

pipeline_v2:
	python run_pipeline_v2.py

ablation_renamed:
	python adversarial_renaming.py
	# After this, manually re-run the LLM pipeline against the renamed
	# dataset and compare F1 with compute_f1_drop() from
	# adversarial_renaming.py

sample_human:
	python sample_pairs.py

kappa:
	python kappa.py

# Verify the seed produces the documented value sequence.
# Run this on every new machine before trusting any results.
verify_reproducibility:
	python -c "from seed_everything import seed_everything; seed_everything()"
	python seed_everything.py

clean_v2:
	rm -rf output/splits/ output/human_baseline/ output/ablation_renamed/
	rm -f output/report_v2_*.json
