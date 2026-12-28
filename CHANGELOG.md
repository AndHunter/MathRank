# Changelog

## [1.0.0] — 2026-12-27

- Added a responsive FastAPI-hosted research demo with locally bundled KaTeX, method comparison, actual search timings, sample queries, and safe text rendering.
- Expanded the separately authored CC0 demo corpus from 24 to 48 prompts; retained the Stage 10 source corpus and measurements as historical artifacts.
- Published English and Russian project guides, a technical report, dataset and model documentation, API reference, portfolio material, research figures, and a browser test.
- Prepared reproducible CPU Docker and CI checks for the demo. No official benchmark result, trained checkpoint, or model parameter was changed for this release.

## [0.1.0] — Stage 10 baseline

- Added versioned indexes, FastAPI search endpoints, a 24-prompt CPU demo corpus, Docker deployment, monitoring, CI checks, and load tests.
- Selected Math BM25 as the primary serving mode after the frozen final benchmark, without claiming a fresh independent evaluation.

Earlier research stages and their artifacts are listed in [the research log](docs/research_log.ru.md).
