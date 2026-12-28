# Dataset documentation

## Research sources

| Source | Role | Pinned revision | Distribution status |
| --- | --- | --- | --- |
| [MathNet](https://huggingface.co/datasets/ShadenA/MathNet) | Source problems for audit and leakage-controlled training/dev construction | `33e6b3bc254e6f0f0c1479b4252f5e9dd551d56c` | Downloaded separately; excluded from Git |
| [MathNet-Retrieve](https://huggingface.co/datasets/ShadenA/MathNet-Retrieve) | Frozen official corpus, queries and tier-specific qrels | `f3ecc756a7487c1a08d7a4bde1158d4091dbeabc` | Downloaded separately; excluded from Git |
| [MathRank original demo examples](../data/demo/README.md) | Public API and UI demonstration | `problems_v1.jsonl`, built from two tracked source files | 48 original prompts in Git; CC0-1.0 wording |

Full file lists and SHA-256 values are in [data/manifest.json](../data/manifest.json). `scripts/download_data.py` checks existing files and obtains missing pinned files; it does not silently replace the manifest. The [MathNet](https://huggingface.co/datasets/ShadenA/MathNet) and [MathNet-Retrieve](https://huggingface.co/datasets/ShadenA/MathNet-Retrieve) dataset cards identify CC BY 4.0. MathNet cautions that rights of individual national organizations may take precedence. Check upstream rights and retain source attribution before redistribution of any individual problem. No upstream problem text is part of the demo corpus.

## Scope and labels

The final retrieval corpus contains **117,088 documents** and **15,000 shared queries**; easy, medium and hard qrels refer to the same query IDs and ranked lists. The published equivalents and near misses are generated and machine-verified, with possible imperfect or missing labels. The benchmark card also notes that pretraining contamination is not ruled out. A gold miss therefore means “the published tier-specific gold was not retrieved,” not “the result is mathematically wrong.”

MathNet has **27,817 source problems** in the pinned snapshot audited here. Leakage screening compared them with **132,088** Retrieve texts from **21,000** families, including **6,000** corpus-only families. **19,292** MathNet problems were excluded directly or by group closure, leaving an independent candidate pool of **8,525**: train **7,644**, dev **881**, with zero group overlap in implemented checks. See [leakage report](../reports/leakage_report.md) for mutually exclusive reasons, near-duplicate thresholds, and residual translation risk.

The controlled dev benchmark uses programmatically verified algebraic transformations; its synthetic labels are not expert-confirmed olympiad equivalence. Generated olympiad pairs requiring review remain outside automated evaluation in `reports/manual_review.csv`. Stage 7's three E5 conditions use comparable, verified training triples. Stage 8's ranker uses disjoint controlled groups. The official MathNet-Retrieve test remained sealed until the frozen Stage 9 run and is not a source of further tuning.

## Public demonstration corpus

`data/demo/problems.jsonl` preserves the 24 Stage 10 examples. `data/demo/extra_problems.jsonl` adds 24 newly authored prompts. `python scripts/build_demo_corpus.py` deterministically writes `data/demo/problems_v1.jsonl` and validates row IDs plus attribution. The release service indexes this 48-prompt file. Each row has `id`, `text`, `source`, and `license`. Its prompts demonstrate interface and index behavior only; there are no relevance judgments and no independent quality estimate for this corpus.

The wording of the original demo prompts is released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) with the recorded source string. The service also returns the source and license for every hit. Mathematical facts and formulas are not claimed as exclusive content.

## Data handling

`data/raw/`, Parquet shards, checkpoints, embeddings, official evaluation payloads, and serving indexes are excluded from Git and Docker build context. Preprocessing preserves raw and cleaned text separately and retains LaTeX and significant mathematical operators. Manifests carry checksums; changing a source or preprocessing version requires rebuilding dependent artifacts. No user query is saved by the demo service by default.
