# MathRank v1.0.1

Engineering and portfolio update. The frozen v1.0.0 research result, trained weights and 15-system benchmark tables are unchanged.

- Full-code Ruff checks, coverage, CPU ML smoke, browser E2E, Docker build and HTTP smoke now run in CI on current Node 24 GitHub Actions.
- CPU service and research dependencies are separated. A fresh clone runs the 48-prompt demo with `python -m pip install -e ".[serve]"` and `python scripts/reproduce.py service`.
- README EN/RU, citation, research figures, code audit, clean-clone guide, self-hosted public Compose configuration and interview notes are included.
- An original 12-query annotation pilot and two-reviewer export workflow are available. **No expert labels or new benchmark metrics exist yet.** Fine-tuning on the proposed independent benchmark has not begun.
- Exact historical Stage 9 source bytes remain at tag `v1.0.0`; its code hashes must not be interpreted as matching the formatted v1.0.1 tree.

The public CPU demo still defaults to Math BM25. That choice was made after the official benchmark and has not received a fresh independent quality evaluation.
