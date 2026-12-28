# MathRank

Исследовательский проект по поиску математически эквивалентных задач. Завершены этапы 1–10: аудит данных, классический, векторный и символьный поиск, контролируемое дообучение E5, гибридное ранжирование, итоговая оценка и поисковый сервис. Все промежуточные оценки проведены на независимых синтетических dev-наборах; на этапе 9 заранее зафиксированные конфигурации оценены на полном официальном MathNet-Retrieve.

## Быстрый запуск

```powershell
python -m pip install -e ".[test]"
python scripts/download_data.py
python scripts/audit_data.py
python scripts/prepare_data.py
python scripts/eda.py
python scripts/run_baselines.py
python -m pytest -q
```

Файл [data/manifest.json](../data/manifest.json) уже содержит ревизии обоих источников и SHA-256 каждого выбранного файла. `download_data.py` повторно проверяет существующие файлы и скачивает только отсутствующие либо повреждённые. Для создания манифеста с текущими ревизиями **в новом проекте без манифеста** предусмотрен `python scripts/download_data.py --init-manifest`; существующий манифест команда не перезаписывает. Данные попадают в `data/raw/` и исключены из Git.

Загружены 56 Parquet-шардов конфигурации `all` из [MathNet](https://huggingface.co/datasets/ShadenA/MathNet) и 5 JSONL-файлов из [MathNet-Retrieve](https://huggingface.co/datasets/ShadenA/MathNet-Retrieve): общий корпус, запросы и qrels для `easy`, `medium`, `hard`. `all` включает страновые конфигурации; три корпуса retrieval и три файла запросов побайтно одинаковы в публикации, поэтому дубликаты не хранятся. TSV qrels дублируют JSONL и не скачиваются.

Результат проверки: [docs/data_audit.md](../docs/data_audit.md) и машинный [data/audit_report.json](../data/audit_report.json). Остальные документы: [разбор статьи](../docs/paper_review.md), [спецификация](../docs/project_specification.md), [гипотезы](../docs/research_hypotheses.md), [протокол оценки](../docs/evaluation_protocol.md).

## Этап 2

Конфигурация `configs/data.yaml` фиксирует seed, долю dev и пороги консервативного поиска пересечений. `prepare_data.py` сохраняет отдельно исходные и очищенные тексты в Parquet под `data/processed/`, извлекает формулы, строит группы и исключает задачи, потенциально пересекающиеся со **всеми** семействами официального Retrieve. Его итог — `data/processed/manifest.json` с размерами и SHA-256 обработанных файлов. `eda.py` создаёт [отчёт EDA](../reports/eda_report.md), [отчёт утечки](../reports/leakage_report.md) и графики в `reports/figures/`.

[Ноутбук EDA](../notebooks/01_eda.ipynb) последовательно пересчитывает подготовку и графики из локальных raw-файлов. [Пилотный dev-набор](../reports/pilot_benchmark.md) расположен в `data/processed/pilot/`: символически проверенные алгебраические задачи и отдельная очередь олимпиадных пар для ручной проверки в `reports/manual_review.csv`. Для автоматических метрик использовать только `pilot/verified_qrels.parquet` и документы `source_type=controlled_algebra`; `pilot/pending_qrels.parquet` не является подтверждённой разметкой.

Фактические размеры исключений и train/dev зафиксированы в [отчёте утечки](../reports/leakage_report.md) и манифесте обработки. Это независимость по выполненным автоматическим проверкам; скрытые переводы без общей нотации возможны. Официальный MathNet-Retrieve остаётся неизменным итоговым тестом заранее выбранных конфигураций.

Источник статьи: локальный `2604.18584v2.pdf`, [arXiv:2604.18584v2](https://arxiv.org/abs/2604.18584). Лицензия на странице датасетов — CC BY 4.0; карточка MathNet отдельно предупреждает, что права отдельных национальных организаций могут иметь приоритет. При использовании сохраняйте атрибуцию и проверяйте происхождение задач.

## Этап 3

`scripts/run_baselines.py` проверяет SHA-256 обработанных файлов этапа 2, строит фиксированный **программно проверенный синтетический dev** (120 запросов из 120 семейств, 360 документов), индексирует один и тот же корпус и оценивает десять заранее заданных конфигураций четырёх методов: word TF-IDF, character TF-IDF, BM25 и mathematics-aware BM25. Конфигурации и seed — в [configs/baselines.yaml](../configs/baselines.yaml). Олимпиадные qrels, ожидающие ручной проверки, и официальный MathNet-Retrieve в этих экспериментах не используются.

Отчёт, реальные примеры ошибок и графики находятся в [baseline_report.md](../reports/baseline_report.md), все агрегированные метрики — в [baseline_results.csv](../reports/baseline_results.csv), а оценки отдельных запросов и выдача — в `reports/baseline_per_query.csv` и `reports/baseline_predictions.jsonl`. [Ноутбук](../notebooks/02_classical_baselines.ipynb) последовательно пересчитывает эксперимент и объясняет результаты. Манифест `reports/baseline_manifest.json` фиксирует версии пакетов, параметры и хеши входов, кода, индексов и результатов. Для повторного запуска достаточно выполнить `python scripts/run_baselines.py` после установки зависимостей; длительности зависят от машины.

На этом искусственном dev mathematics-aware BM25 улучшил Recall@10 с 0.250 до 0.500 относительно обычного BM25. Дополнительная нормализация обозначений не изменила Recall@10. Эти 120 запросов построены по четырём шаблонам и не дают основания подтвердить гипотезу H1 для олимпиадных задач. Индексы сохраняются в `data/indices/`, API всех моделей поддерживает `fit`, `search`, `save`, `load`.

## Этап 4

Три замороженных локальных энкодера — E5-small, BGE-M3 и Qwen3-Embedding-0.6B — сравниваются с word TF-IDF, обычным BM25 и math-aware BM25. Полные commit SHA, префиксы, инструкции, длины и размер пакетов зафиксированы в [configs/dense.yaml](../configs/dense.yaml). Поиск использует L2-нормализованные векторы и точный FAISS `IndexFlatIP`; при отсутствии FAISS доступен точный NumPy fallback. Веса и кеш embeddings хранятся локально под `data/model_cache/` и `data/embeddings/` и исключены из Git.

Запуск: `python scripts/run_dense_baselines.py`, затем `python scripts/summarize_dense.py`. [Отчёт](../reports/dense_report.md), [таблица результатов](../reports/dense_results.csv), [ноутбук](../notebooks/03_dense_retrieval.ipynb), предсказания по запросам и SHA-манифест находятся в `reports/`. Исходные данные этапа 3 сохранены в `reports/stage3_original/`; [аудит top-K](../reports/stage3_score_audit.md) объясняет исправление Recall@100 для word TF-IDF.

Основная оценка использует прежние 120 проверенных запросов без изменения корпуса. Дополнительные 80 запросов охватывают четыре новых контролируемых алгебраических шаблона. Расширенный корпус из 800 документов включает 200 задач независимого MathNet dev-пула с **неполной разметкой**, поэтому его метрики не рассчитываются. Ни одна конфигурация не выбиралась по официальному MathNet-Retrieve; выводы относятся только к этим контролируемым наборам.

## Этап 5

Ограниченный безопасный парсер SymPy (`src/preprocessing/math_parser.py`) строит AST, извлекает структурные признаки и возвращает три исхода проверки: `Equivalent`, `Non-equivalent`, `Unknown`. Символический поиск индексирует канонические сигнатуры и токены дерева; отдельный AST baseline использует только структурное сходство. ОДЗ сохраняется при сокращении рациональных выражений.

Запуск: `python scripts/run_symbolic_experiments.py`, `python scripts/build_symbolic_notebook.py`, `python -m pytest -q`. [Протокол](../docs/symbolic_protocol.md), [отчёт](../reports/symbolic_report.md), [результаты](../reports/symbolic_results.csv), [ноутбук](../notebooks/04_symbolic_retrieval.ipynb) и [манифест](../reports/symbolic_manifest.json) содержат проверяемые результаты для двух независимых контролируемых dev-наборов. E5 и Qwen3 взяты из артефактов этапа 4 после проверки SHA-256 и пересчёта метрик. Покрытие 881 реальной задачи MathNet измерено отдельно; непроверенные олимпиадные qrels не участвуют в оценке. Все 20 пар в `reports/manual_review.csv` по-прежнему ожидают экспертной проверки.

## Этап 6

`python scripts/build_training_dataset.py` создаёт контролируемые алгебраические пары и тройки из независимых train-источников MathNet. Положительные и отрицательные метки в supervised-файлах проверяются символьно; реальные олимпиадные кандидаты из 7 644 train-задач попадают только в отдельную очередь ручной проверки. Для сопоставимых будущих экспериментов подготовлены A (случайные negatives), B (hard negatives) и C (смешанный набор) с одинаковыми положительными парами и числом троек. Замороженный E5, BM25, Math BM25 и Symbolic Retrieval используются только для поиска кандидатов, без обучения.

[Протокол подготовки](../docs/training_data_protocol.md), [обучающие файлы и манифест](../data/processed/training/manifest.json), [отчёт о датасете](../reports/training_dataset_report.md), [отчёт о mining](../reports/mining_report.md) и [ноутбук](../notebooks/05_hard_negative_mining.ipynb) фиксируют объёмы, происхождение меток, контроль утечек и ограничения. Для построения ноутбука: `python scripts/build_mining_notebook.py`.

## Этап 7

`python scripts/train_encoder.py` обучает три независимые версии закреплённого multilingual E5-small с одинаковым бюджетом: A со случайными, B со сложными и C со смешанными отрицательными примерами. Используются только проверенные контролируемые тройки. Local InfoNCE учитывает один positive и два verified negative; другие документы батча не считаются автоматически отрицательными. Чекпоинты и экспортированные веса находятся в `data/checkpoints/stage7/` и исключены из Git.

После обучения `python scripts/evaluate_encoder.py` оценивает frozen E5 и A/B/C на двух прежних dev-наборах и отдельном 80-групповом holdout. [Протокол](../docs/finetuning_protocol.md), [отчёт](../reports/training_report.md), [результаты](../reports/finetuning_results.csv), [манифест](../reports/finetuning_manifest.json) и [ноутбук](../notebooks/06_encoder_finetuning.ipynb) содержат фактические метрики и ограничения. Построение ноутбука: `python scripts/build_finetuning_notebook.py`.

## Этап 8

Три retriever — Math BM25, выбранный на этапе 7 E5-C и Symbolic — формируют top-100, затем RRF объединяет кандидатов с фиксированным бюджетом 200. `TwoStageRetriever` выполняет полный поиск и reranking через единый `fit/search`. Групповой CatBoostRanker обучен на **240 новых программно проверенных группах**, не использованных при обучении E5-C. Для ablation все ранжировщики получают один и тот же сохранённый пул; неподтверждённые олимпиадные пары остаются в отдельной очереди ручной проверки. Ни официальный тест, ни holdout этапа 7 не используются для настройки.

```powershell
python -m pip install -e ".[test,dense,ranking]"
python scripts/build_ranking_dataset.py
python scripts/train_ranker.py
python scripts/run_hybrid_experiments.py
python scripts/measure_hybrid_artifacts.py
python scripts/build_hybrid_notebook.py
python scripts/finalize_hybrid_manifest.py
python -m pytest -q
```

[Протокол](../docs/hybrid_protocol.md), [отчёт](../reports/hybrid_report.md), [результаты](../reports/hybrid_results.csv), [ablation](../reports/ablation_results.csv), [ноутбук](../notebooks/07_hybrid_ranking.ipynb) и [манифест](../reports/hybrid_manifest.json) содержат код, метрики, графики, выдачи и хеши. На двух контролируемых dev-наборах Symbolic Retrieval и выбранный CatBoost достигают Hit@1=1.0; гибрид **не улучшает** Symbolic и работает медленнее. H3/H4 пока не подтверждены. Эти результаты не показывают качество на реальных олимпиадных задачах.

## Этап 9

На общем корпусе из 117 088 документов для 15 000 запросов получены и сохранены top-100 выдачи 15 заранее зафиксированных конфигураций. Одни и те же выдачи оценены по отдельным qrels easy, medium и hard. Freeze конфигурации, чекпоинтов и исходных данных: [манифест эксперимента](../reports/final_experiment_manifest.json); контрольные суммы выдач и результатов: [манифест метрик](../reports/final_metrics_manifest.json). Три технические поправки до открытия qrels задокументированы в [отчёте](../reports/final_report.md); после получения результатов параметры не менялись.

Лучший hard Recall@10 в этом запуске — **18,75%** у Math BM25 с нормализацией нотации. Полный гибрид получил **4,21%** и уступил этому одиночному методу. H1–H4 не подтвердились, для H5 недостаточно доказательств. Выводы ограничены опубликованной машинной разметкой, одним seed обучения и текущим релизом теста. [Полная таблица](../reports/final_results.csv), [парные интервалы и ablation](../reports/final_ablation.csv), [анализ ошибок](../reports/error_analysis.md), [выводы по гипотезам](../reports/hypotheses_summary.md) и [выполненный ноутбук](../notebooks/08_final_evaluation.ipynb) содержат детали.

Для воспроизведения после подготовки данных и артефактов этапов 1–8:

```powershell
python -m pip install -e ".[test,dense,ranking]"
python scripts/freeze_final_benchmark.py
python scripts/run_final_benchmark.py --official
python scripts/analyze_final_results.py
python scripts/build_final_figures.py
python scripts/write_final_reports.py
python scripts/build_final_notebook.py
python -m pytest -q
```

Полный прогон может занимать много часов. Индексы, кеш embeddings, фиксированный пул кандидатов и сохранённые выдачи находятся в `data/final_benchmark/official/` и исключены из Git. [Протокол](../docs/final_benchmark_protocol.md) описывает изоляцию qrels, метрики и условия сравнения.

## Этап 10

CPU-сервис FastAPI использует Math BM25 как основной режим и Symbolic как альтернативу. E5 и гибрид с CatBoost подключаются только при наличии локальных закреплённых весов. Для запуска, API и Docker см. [инструкцию развёртывания](../docs/deployment.md); фактические измерения и ограничения — в [production_report.md](../reports/production_report.md). Основной метод выбран после итогового теста этапа 9; отдельной независимой оценки этого решения пока нет.

