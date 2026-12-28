# MathRank — portfolio material

## Personal-site project description

**MathRank · Mathematical search from research to a CPU service.** I built a leakage-audited retrieval study and a FastAPI demo that compares lexical, symbolic, dense and hybrid methods. In a frozen 15-system evaluation on 117,088 MathNet-Retrieve documents and 15,000 shared queries, math-aware BM25 reached 18.75% hard Recall@10 versus 10.46% for ordinary BM25 (+8.29 percentage points; paired 95% CI [7.74, 8.85]). Equal-budget hard-negative E5 and CatBoost hybrid experiments did not beat the strongest sparse baseline, and I report those failures. The public CPU demo serves 48 independently authored CC0 prompts with versioned indexes, checksums, Docker and CI. The primary method was selected after the official benchmark and awaits a new expert-verified independent test.

**Role and evidence:** solo implementation across data preparation, leakage checks, baselines, fine-tuning, fixed-pool ranking, evaluation, API and release engineering. [Code and demo instructions](../README.md) · [Frozen result table](../reports/final_results.csv) · [Research protocol](evaluation_protocol.md) · [Code audit](../reports/code_audit.md) · [Independent benchmark plan](independent_benchmark.md).

## Short description · English

MathRank is an end-to-end mathematical information retrieval project: leakage-audited data preparation, classical and dense baselines, verified contrastive fine-tuning, symbolic parsing, candidate fusion, CatBoost learning to rank, a frozen 15-system benchmark, and a versioned FastAPI demo. On 117,088 documents and 15,000 shared MathNet-Retrieve queries, mathematics-aware BM25 reached 18.75% hard Recall@10, +8.29 percentage points over BM25 (paired 95% CI [7.74, 8.85]). The project also reports negative hard-negative and hybrid results rather than concealing them.

## Краткое описание · русский

MathRank — исследовательский проект по поиску математически эквивалентных задач: аудит утечек данных, классический и векторный поиск, символьный разбор, проверенное контрастивное дообучение, объединение кандидатов, CatBoost-ранжирование, зафиксированный финальный benchmark и FastAPI-демо. На 117 088 документах и 15 000 запросах MathNet-Retrieve математически ориентированный BM25 достиг 18,75% hard Recall@10: +8,29 процентного пункта относительно BM25 (парный 95% интервал [7,74; 8,85]). Отрицательные результаты обучения на hard negatives и гибрида также опубликованы.

## Extended technical description

The system starts with pinned MathNet and MathNet-Retrieve revisions, SHA-256 manifests, EDA, scalable duplicate checks, and family-level train/dev separation. Controlled algebra transformations are verified programmatically; unreviewed olympiad pairs never become supervised qrels. Retrieval implementations share a fit/search/save/load interface and include TF-IDF, BM25, Math BM25, frozen dense encoders, bounded symbolic matching, and three equal-budget E5 fine-tunes. Fusion and CatBoostRanker operate on a fixed candidate pool to enable valid ablations. The final protocol freezes configurations before opening the official qrels, then evaluates the same rankings across easy, medium and hard tiers with paired bootstrap intervals and per-query error analysis.

For deployment, the CPU FastAPI service defaults to Math BM25, loads checksum-verified versioned indexes, exposes health/readiness/version endpoints, bounds parser and query cost, and avoids logging query contents. A small responsive web interface renders LaTeX locally and compares available methods. The public corpus contains 48 independently authored CC0 prompts; it has no relevance judgments and is not used to claim retrieval quality. Docker, CI, integration tests and a browser test cover the release workflow.

## Resume bullets · English

- Built a leakage-audited mathematical retrieval pipeline and benchmarked **15 fixed configurations on 117,088 documents and 15,000 queries**, retaining per-query outputs and paired confidence intervals.
- Implemented mathematics-aware BM25, symbolic parsing, **three verified E5 contrastive fine-tunes**, RRF fusion, and CatBoost learning to rank; demonstrated **+8.29 pp hard Recall@10** for Math BM25 over BM25 (95% CI **[7.74, 8.85]**) and documented negative transfer results.
- Delivered a **versioned FastAPI search service** with checksum-verified indexes, a LaTeX web demo, CPU Docker deployment, monitoring, API/browser tests, and reproducible configuration.

## Пункты для резюме · русский

- Построил пайплайн поиска математических задач с аудитом утечек и проверил **15 зафиксированных конфигураций на 117 088 документах и 15 000 запросах**, сохранив выдачи и парные доверительные интервалы.
- Реализовал Math BM25, символьный разбор, **три проверенных контрастивных дообучения E5**, RRF и CatBoostRanker; получил **+8,29 п.п. hard Recall@10** относительно BM25 (95% ДИ **[7,74; 8,85]**) и задокументировал отрицательные результаты переноса.
- Подготовил **FastAPI-сервис с версионируемыми индексами**, проверкой контрольных сумм, LaTeX-демо, CPU Docker, мониторингом и API/browser-тестами.

## Technologies

Python, pandas, PyArrow/Parquet, scikit-learn TF-IDF, sparse BM25, SymPy, PyTorch, Hugging Face Transformers, FAISS or NumPy exact vector search, contrastive InfoNCE, RRF, CatBoostRanker, FastAPI, Pydantic, local KaTeX, Docker, pytest, Playwright, Ruff, GitHub Actions. Large upstream data and weights are external to Git.

## Research findings and cautions

- Math BM25 notation normalization yielded the strongest official hard Recall@10 among tested systems at 18.75%; BM25 was 10.46%.
- Hard-negative E5-B scored 0.31% hard Recall@10 versus 3.73% for equal-budget random-negative E5-A. The full hybrid scored 4.21%, below standalone Math BM25 and Symbolic on hard.
- Controlled synthetic dev success did not transfer to olympiad-style hard qrels. Published qrels are machine-verified but incomplete; training used one seed. The primary service method was selected after the official benchmark and has no fresh independent evaluation.

## Demo screenshots and research visuals

![FastAPI web demo after comparing two methods](assets/demo.png)

![Architecture](assets/architecture.svg)

![Official quality by tier](assets/official_tiers.png)

![Quality and latency](assets/quality_latency.png)

For deeper context: [technical report](../reports/technical_report.md), [model card](model_card.md), [dataset documentation](datasets.md), and [API](api.md). This material describes a completed research project, not a deployed commercial product or a user-adoption claim.
