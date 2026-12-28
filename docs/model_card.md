# Model card: MathRank retrieval service v1.0.0

## Summary and intended use

MathRank is a research and demonstration system for retrieving related mathematical problem statements. The default CPU method is mathematics-aware BM25 (`math_bm25`), with notation normalization enabled and variable canonicalization disabled. The public service indexes 48 original CC0 educational prompts. It is suitable for inspecting rankings and API/index behavior, **not** for asserting proof of equivalence or measuring real-world user quality.

The primary method was selected **after** the frozen final MathNet-Retrieve benchmark. The selection has no new independent test. Scores are internal ranking values, not probabilities, and should not be compared numerically across methods.

## Methods and provenance

| Method | Status in CPU demo | Provenance |
| --- | --- | --- |
| Math BM25 | Default | Sparse index built locally from `configs/production.yaml`; `k1=1.2`, `b=0.75`, normalize notation, retain variable names. |
| Symbolic | Enabled | Bounded mathematical parser and symbolic retrieval; may return unknown for unsupported expressions. |
| Frozen E5 | Optional | [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), pinned revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`; local weights checked against SHA-256 in `configs/production.yaml`. Its model card lists MIT. |
| Hybrid + CatBoost | Optional | Stage 7 E5-C and Stage 8 ranker checkpoints, checked by SHA-256; no retraining at serving time. |

The Stage 4 research also examined [BGE-M3](https://huggingface.co/BAAI/bge-m3) (MIT on its model card) and [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (Apache 2.0 on its model card); neither is a default production option. Upstream models retain their own licenses. The fine-tuned E5 checkpoints are derived artifacts and excluded from Git. Consult upstream model and dataset terms before distributing weights.

## Evaluation

The frozen Stage 9 run evaluated **15 configurations**, **117,088 documents**, and **15,000 queries**, with the same ranked lists scored separately against easy/medium/hard published qrels. On hard Recall@10, default Math BM25 notation achieved **18.75%**; plain BM25 **10.46%**; frozen E5 **1.45%**; the full hybrid **4.21%**. The Math BM25 advantage over BM25 was **+8.29 percentage points**, paired 95% bootstrap CI **[7.74, 8.85]**. Results for all configurations and metrics are in [final_results.csv](../reports/final_results.csv); paired comparisons in [final_ablation.csv](../reports/final_ablation.csv).

Three E5 fine-tunes were completed with equal-budget verified triples: A random negatives, B hard negatives, C mixed. Official hard Recall@10 was **3.73%**, **0.31%**, and **0.80%**, respectively; the hard-negative condition did not outperform the random-negative control. The full hybrid also underperformed Math BM25. These findings are specific to the pinned benchmark, training seed, and configurations. H1–H4 were not confirmed; H5 lacked sufficient evidence under its intended interpretation.

## Limitations and risks

- The published qrels are machine-generated and may miss valid equivalents. A retrieved near miss is inferred from benchmark construction, not independent expert proof.
- Controlled synthetic algebra dev data are narrower than olympiad conditions; symbolic 100% on one controlled set did not transfer to official hard qrels.
- Original problems could be present in pretrained model data. Dense results cannot establish contamination-free generalization.
- Full mathematical equivalence may require reading the complete problem, quantifiers, domains, and diagrams. The parser intentionally returns `Unknown` on unsupported or complex expressions.
- Fine-tuning used one seed. The public demo corpus has no qrels and does not provide quality statistics.

## Operational controls

Indexes are versioned against corpus, parameters, source implementation, library versions, and model weight hashes where applicable. Loading rejects incompatible or corrupted indexes. Query text and LaTeX lengths, parser complexity, concurrency, queue time, and request time are bounded. The API does not expose a path argument or log query contents by default. See [deployment](deployment.md) and [API](api.md).
