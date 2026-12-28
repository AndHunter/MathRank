# MathRank: 40 technical interview questions with answers

Each answer refers to the current implementation or frozen report. The official MathNet-Retrieve result is a single released benchmark, not an independent test of the post-benchmark service choice.

## Retrieval and mathematical text

1. **What does BM25 score?** It sums term contributions weighted by inverse document frequency and a term-frequency saturation factor, with document-length normalization controlled by `b`; see `src/retrieval/bm25.py`.
2. **Why use postings instead of a dense query–document matrix?** Each query visits only postings for its terms, retaining sparse corpus scaling. `BM25Retriever.fit` stores term-to-document arrays.
3. **What do `k1` and `b` control?** `k1` changes frequency saturation; `b` changes length normalization. The service fixes them at 1.2 and 0.75 in `configs/production.yaml`.
4. **Why can word TF-IDF miss a mathematical distinction?** A sign or relation can be discarded or diluted by lexical tokens. `MathTokenizer` explicitly emits operator and relation tokens.
5. **How does math-aware BM25 differ from ordinary BM25?** It reuses the same scoring engine but replaces word tokenization with mathematics-aware tokens (`src/retrieval/bm25.py`, `src/preprocessing/math_tokenizer.py`).
6. **Does notation normalization equal variable canonicalization?** No. The former aligns equivalent spellings such as LaTeX and Unicode relations; the latter maps variable names. Frozen hard R@10 was 18.75% for notation normalization and 16.03% for variable canonicalization.
7. **Why preserve domain restrictions?** A condition such as `x > 0` can change the solution set, so relation and numeric tokens must survive preprocessing.
8. **How are score ties resolved?** `rank_scores` sorts by descending score and then document ID, yielding stable top K even for zeros and ties (`src/retrieval/base.py`).
9. **Why separate Hit@K from Recall@K?** Hit asks whether any relevant document appears; Recall divides the count found by the number of relevant documents. They differ for multi-positive queries (`src/evaluation/metrics.py`).
10. **Why is any-equivalent Hit a separate diagnostic?** It uses a broader equivalence view than the published tier-specific qrels; mixing its numerator with tier Recall would misstate the evaluation protocol (`docs/evaluation_protocol.md`).

## Dense retrieval and contrastive learning

11. **How is cosine search implemented?** Embeddings are L2-normalized; an inner product then equals cosine similarity. `VectorIndex` uses exact FAISS `IndexFlatIP` or NumPy (`src/retrieval/vector_index.py`).
12. **What happens to a zero vector?** `l2_normalize` rejects it, avoiding undefined cosine scores.
13. **How are FAISS ties handled?** Exact flat search expands the fetched set if a tie crosses the cutoff, then uses document ID as the deterministic tie breaker.
14. **Why are E5 query and passage prefixes necessary?** The model's retrieval training distinguishes the two roles. Both inference and training use `query: ` and `passage: ` (`src/models/encoder.py`, `src/training/trainer.py`).
15. **What pooling is used for E5 training?** Attention-mask-weighted mean pooling followed by L2 normalization (`src/training/trainer.py`).
16. **What does local InfoNCE optimize?** It increases the relative score of a positive against in-batch and supplied negatives under a temperature-scaled softmax (`src/training/losses.py`).
17. **Why are hard negatives risky?** A near-miss can be truly equivalent or close enough to teach the wrong boundary; hard-negative selection can also overfit synthetic patterns. E5-B reached only 0.31% official hard R@10 versus 3.73% for equal-budget random-negative E5-A.
18. **How was the random-negative control made comparable?** Stage 7 used the same base E5, verified training examples and matched training budget for A/B/C; negative strategy changed (`reports/training_report.md`).
19. **Can one training seed establish general superiority?** No. The frozen experiment used one seed; Stage 12's planned independent study requires at least three and confidence intervals.
20. **Why pin model revisions and hashes?** A model name can move to different weights. The dense and final manifests bind revisions and file hashes; weights are external to Git.

## Symbolic methods, fusion and ranking

21. **What is the symbolic parser's failure state?** It can return unknown for unsupported or ambiguous expressions; it does not force an equivalence verdict (`src/features/equivalence.py`).
22. **Why bound symbolic parsing?** User expressions can be computationally expensive. The serving path limits input size, token count, depth, operations and exponent size (`src/preprocessing/math_parser.py`).
23. **What is RRF?** Reciprocal rank fusion sums `1/(k + rank)` across source lists, avoiding direct comparison of incomparable score scales (`src/retrieval/fusion.py`).
24. **Why keep a fixed candidate pool for reranker ablations?** Otherwise a change in retrieval recall could be mistaken for a ranker effect. Stage 9 freezes a common pool of 200 per query.
25. **What can a CatBoostRanker change?** It reorders candidates using lexical, symbolic and retrieval features; it cannot recover a relevant document absent from the candidate pool (`src/ranking/workflow.py`).
26. **Why did the full hybrid not win?** On the frozen hard tier it reached 4.21% R@10 versus 18.75% for Math BM25. Error analysis found many component hits lost after fusion/reranking; the current evidence does not isolate a universal cause (`reports/error_analysis.md`).
27. **Can RRF scores be compared to BM25 scores as probabilities?** No. Both are method-specific ranking values, not calibrated equivalence probabilities. The API labels them as scores only.
28. **Why does the service default to Math BM25?** It had the best hard R@10 among frozen configurations and a favorable CPU cost. This decision was made after opening the final test and has no fresh independent quality validation.

## Evaluation, statistics and leakage

29. **How is MRR@10 computed?** It is the inverse rank of the first relevant result within ten, or zero when absent (`src/evaluation/metrics.py`).
30. **How is nDCG@10 computed?** It discounts graded relevance by logarithmic rank and divides by the ideal discounted gain (`src/evaluation/metrics.py`).
31. **What happens to duplicate result IDs?** Only the first occurrence remains before metrics are computed, and subsequent ranks are compacted.
32. **Why use paired bootstrap intervals?** Each system is scored on the same query IDs; resampling paired query differences preserves that dependence. The official report used 10,000 resamples.
33. **Are easy, medium and hard 45,000 independent queries?** No. They are three label tiers for the same 15,000 queries, so treating them as independent triples exaggerates precision.
34. **Why is the 120-query dev-to-official gap descriptive?** Corpora, query sets and label procedures differ; the difference is not a paired causal effect (`reports/final_report.md`).
35. **How was train/test overlap checked?** IDs, raw and normalized text, scalable near-duplicate candidates and family membership were compared against all retrieval families, including corpus-only ones (`reports/leakage_report.md`).
36. **Why can a returned equivalent still be scored wrong?** Published qrels are machine-verified but incomplete; another valid equivalent may not be labeled. Any-equivalent diagnostics and manual error analysis address this limit.
37. **What makes the new annotation pilot ineligible for training now?** Its 12 authored queries and 36 pairs are unreviewed; there is no expert gold and no completed cross-corpus overlap audit (`docs/independent_benchmark.md`).

## Serving and reproducibility

38. **How does the API reject a bad or missing index?** `/health` remains alive while `/ready` reports 503 until the versioned checksum-verified primary index loads (`src/api/main.py`, `src/serving/runtime.py`).
39. **What protects query privacy in the default service?** Validation bounds text and LaTeX; request logs contain endpoint, status, duration and request ID, not query bodies (`src/api/main.py`). Operators must still protect their host and proxy logs.
40. **Why use `v1.0.0` for exact final-benchmark replay?** The frozen manifest pins 21 source-file byte hashes, all matching that tag. Later broad formatting changed 17 hashes without changing reported metrics; `docs/reproducibility.md` records the boundary.
