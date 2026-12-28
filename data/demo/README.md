# MathRank demo corpus

`problems.jsonl` is the original 24-prompt Stage 10 corpus. `extra_problems.jsonl` adds 24 newly written algebra, geometry, calculus, number theory, probability, and combinatorics prompts. `problems_v1.jsonl` is the deterministic 48-prompt release corpus used by `configs/production.yaml`. Regenerate it with `python scripts/build_demo_corpus.py`.

The prompts contain no MathNet or MathNet-Retrieve records, qrels, identifiers, or excerpts. Source and license metadata are stored with every row. The original prompt wording in this directory is released under CC0-1.0 for redistribution with attribution to “MathRank original demo examples”; mathematical facts and formulas themselves are not claimed as exclusive content.

This small corpus demonstrates the API and index lifecycle. It is not a relevance benchmark, and its search results must not be reported as independent model quality estimates. Stage 10's [production report](../../reports/production_report.md) measures the retained 24-prompt corpus; release performance checks are reported separately.
