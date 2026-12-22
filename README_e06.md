# E06: Dynamic Meta-Aware RAG Robustness & Generalization

This directory contains the experimental artifacts, datasets, and scripts for **Experiment E06**.

## Execution Instructions:
```powershell
python scripts/48_build_e06_benchmark.py
python scripts/48_run_e06_robustness.py
python scripts/49_build_e06_artifacts.py
python scripts/49_validate_e06.py
```

## Structure:
- `mlbb_dynamic_dataset/processed/e06_benchmark_queries.csv`: 96 stress queries across E06-A..D.
- `mlbb_dynamic_dataset/processed/e06_gold_set.csv`: 288 gold evidence mappings.
- `results/e06_main_results.csv`: Primary summary table comparing R1, R2, R3.
- `results/e06_subexperiment_breakdown.csv`: Detailed performance breakdown.
- `results/e06_statistical_comparison.csv`: Wilcoxon signed-rank test results.
- `results/e06_report.md`: Formal research report.
