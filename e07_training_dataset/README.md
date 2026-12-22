# MLBB Dynamic Meta-Aware AI Coaching Dataset (E07)

This dataset is designed for training, fine-tuning, and evaluating LLM-based esports coaches for Mobile Legends: Bang Bang (MLBB).

## Dataset Structure:
- `train/`: 68 training examples (JSONL, JSON, CSV).
- `validation/`: 14 validation examples (JSONL, JSON, CSV).
- `test/`: 14 holdout test examples (JSONL, JSON, CSV).
- `metadata/`: Dataset card, schema, and statistical breakdown.
- `prompts/`: Standard system, coaching, and metadata-aware prompt templates.
- `human_evaluation_template.csv`: Standardized scoring sheet for expert human evaluations.

## Data Provenance:
All evidence documents originate from verified tournament executions and official balance notes. Zero synthetic matches or lookahead leakage.
