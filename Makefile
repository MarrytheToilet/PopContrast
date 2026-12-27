.PHONY: summaries figures check analysis-inputs test quick search plan

analysis-inputs:
	python scripts/check_results.py --check-inputs

summaries: analysis-inputs
	python -m experiments.benchmark.summarize

figures: analysis-inputs
	python -m experiments.figures.build_tables
	python -m experiments.figures.estimator_stability --output-dir results/tables
	python -m experiments.figures.publication

check: analysis-inputs
	python scripts/check_results.py

# CPU checks for scoring, ties, samplers, and model/cache equivalence.
test:
	python -m unittest discover -s experiments/benchmark -t . -p 'test_*.py'
	python -m unittest reproduction.test_reproduction

# Fresh-checkout entry points. Neither requires external model or data files.
quick: search
	python -m reproduction.quick --check

search:
	python -B -m reproduction.search

plan:
	python -m reproduction.full --suite all --dry-run
