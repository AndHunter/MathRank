"""Write result-dependent Stage 9 reports from sealed, precomputed artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def pct(value: float) -> str:
    return "—" if pd.isna(value) else f"{100 * value:.2f}"


def number(value: float, digits: int = 2) -> str:
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        + [
            "| "
            + " | ".join(
                str(item).replace("|", "\\|").replace("\n", " ") for item in row
            )
            + " |"
            for row in rows
        ]
    )


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def comparison(
    ablation: pd.DataFrame, name: str, metric: str = "recall@10"
) -> pd.Series:
    frame = ablation[
        (ablation.comparison == name)
        & (ablation.tier == "hard")
        & (ablation.metric == metric)
    ]
    if len(frame) != 1:
        raise ValueError(f"Missing frozen comparison: {name}/{metric}")
    return frame.iloc[0]


def row_ci(row: pd.Series) -> str:
    return (
        f"{pct(row['difference'])} п.п. [95% CI {pct(row['ci95_low'])}; "
        f"{pct(row['ci95_high'])}]"
    )


def excerpt(value: str, limit: int = 190) -> str:
    text = " ".join(str(value).split())
    return text[:limit] + ("…" if len(text) > limit else "")


def write_hypotheses(
    results: pd.DataFrame, ablation: pd.DataFrame, diagnostic: dict
) -> dict[str, str]:
    hard = results[results.tier == "hard"].set_index("system")
    easy = results[results.tier == "easy"].set_index("system")
    h1 = comparison(ablation, "H1")
    h2f = comparison(ablation, "H2_B_vs_frozen")
    h2a = comparison(ablation, "H2_B_vs_A")
    h3 = comparison(ablation, "H3", "recall@1")
    h4 = comparison(ablation, "H4")
    h4_symbolic = comparison(ablation, "H4_vs_symbolic")
    h4_sparse_gap = (
        hard.loc["full_hybrid", "recall@10"]
        - hard.loc["math_bm25_notation", "recall@10"]
    )
    h1_preserve = (
        easy.loc["math_bm25_variables", "recall@100"]
        - easy.loc["math_bm25_raw", "recall@100"]
        >= -0.01
    )
    verdicts = {
        "H1": "Подтверждена в рамках эксперимента"
        if h1.difference >= 0.01 and h1.ci95_low > 0 and h1_preserve
        else "Не подтверждена",
        "H2": "Подтверждена в рамках эксперимента"
        if h2f.difference >= 0.01
        and h2f.ci95_low > 0
        and h2a.difference >= 0.01
        and h2a.ci95_low > 0
        else "Не подтверждена",
        "H3": "Подтверждена в рамках эксперимента"
        if h3.difference >= 0.01 and h3.ci95_low > 0
        else "Не подтверждена",
        "H4": "Не подтверждена",
        "H5": "Недостаточно доказательств",
    }
    rows = [
        [
            "H1",
            "Math BM25 с нормализацией переменных − тот же BM25 по исходной нотации",
            row_ci(h1),
            verdicts["H1"],
        ],
        [
            "H2",
            "E5-B hard negatives − frozen; E5-B − E5-A random negatives",
            f"{row_ci(h2f)}; {row_ci(h2a)}",
            verdicts["H2"],
        ],
        [
            "H3",
            "CatBoost с математическими парными признаками − та же модель без них; R@1",
            row_ci(h3),
            verdicts["H3"],
        ],
        [
            "H4",
            "Полный hybrid − E5-C; отдельно против Symbolic и Math BM25",
            f"E5-C: {row_ci(h4)}; Symbolic: {row_ci(h4_symbolic)}; "
            f"Math BM25: {pct(h4_sparse_gap)} п.п.; "
            f"P95={number(hard.loc['full_hybrid', 'latency_p95_ms'])} мс",
            verdicts["H4"],
        ],
        [
            "H5",
            "E5-C − frozen: изменение разрыва easy/hard (только диагностический прокси)",
            f"{pct(diagnostic['paired_easy_hard_gap_reduction'])} п.п. "
            f"[95% CI {pct(diagnostic['ci95_low'])}; {pct(diagnostic['ci95_high'])}]",
            verdicts["H5"],
        ],
    ]
    text = (
        """# Итог гипотез H1–H5

Критерии зафиксированы в [research_hypotheses.md](../docs/research_hypotheses.md) до официального прогона. Главная проверка — hard Recall@10, практический порог +1 процентный пункт и нижняя граница парного 95% bootstrap CI выше нуля. Для H3 заранее задана hard Recall@1. Конфигурации и код зафиксированы в `final_experiment_manifest.json`.

"""
        + md_table(["Гипотеза", "Контроль", "Официальная разница", "Вывод"], rows)
        + "\n\n"
    )
    text += (
        "Для H1 дополнительное условие сохранения easy R@100 "
        + ("выполнено" if h1_preserve else "не выполнено")
        + ". "
        + "Для H2 контроль E5-A и E5-B обучались с одинаковым бюджетом. На независимых dev этапа 7 эффект B против A был неоднородным: B превосходил A на supplemental-80, но уступал на original-120 и holdout-80 по R@10; официальный вывод относится к иной выборке. "
        + "Для H3 обе модели ранжируют один и тот же сохранённый пул кандидатов. "
        + "Для H4 зафиксированное сравнение с E5-C положительно и бюджет P95 500 мс соблюдён, но исходная гипотеза о превосходстве над сильным одиночным поиском не выполнена: полный hybrid уступает Symbolic и Math BM25 на hard. Выбор E5-C как единственного H4-контроля в конфигурации был уже исходного критерия «лучший одиночный sparse/dense»; положительный результат против него нельзя выдавать за подтверждение всей H4. "
        + "Для H5 официальный easy/hard измеряет сложность переформулировки **документа**, а не изолированную замену нотации или формы **запроса**; поэтому он не может подтвердить исходную гипотезу.\n\n"
        + "У easy, medium и hard общие 15 000 запросов. Bootstrap ресэмплирует query ID попарно, но не измеряет разброс обучения между seed: Stage 7 выполнен с одним seed.\n"
    )
    (REPORTS / "hypotheses_summary.md").write_text(text, encoding="utf-8")
    return verdicts


def write_error_analysis(
    results: pd.DataFrame,
    groups: pd.DataFrame,
    examples: pd.DataFrame,
    counts: dict,
    near_miss: pd.DataFrame,
    ranking_differences: pd.DataFrame,
) -> None:
    rows = [[name, str(count)] for name, count in counts.items()]
    text = (
        """# Анализ ошибок итогового бенчмарка

Все подсчёты выполнены после сохранения и проверки 15 выдач на официальном корпусе. «Ошибка» означает отсутствие опубликованного gold-документа в top-K для конкретного уровня. Другие математически эквивалентные документы могут не быть размечены; совпадение одной формулы также не доказывает эквивалентности полной задачи.

## Взаимное дополнение и ухудшение

"""
        + md_table(["Диагностическая группа (hard R@10)", "Запросов"], rows)
        + "\n\n"
    )
    text += (
        "Группы подсчитаны попарно на одних и тех же 15 000 query ID. "
        "`symbolic_rescues_both` требует, чтобы Symbolic нашёл hard gold в top-10, "
        "а Math BM25 и E5-C не нашли. `hybrid_loses_to_component` показывает потерю "
        "ранее найденного hard gold после объединения/переранжирования. "
        "`reranker_hurts_rrf` и `reranker_improves_rrf` сравнивают одни и те же кандидаты.\n\n"
    )
    diff_rows = [
        [
            row.left,
            row.right,
            str(row.different_top100),
            str(row.different_top10),
            str(row.different_top1),
        ]
        for row in ranking_differences.itertuples()
    ]
    text += "### Изменения выдачи за агрегированными метриками\n\n"
    text += (
        md_table(
            ["Модель 1", "Модель 2", "Разные top-100", "Разные top-10", "Разный top-1"],
            diff_rows,
        )
        + "\n\n"
    )
    text += (
        "`ranker_math` и `full_hybrid` дали буквально одинаковый порядок для "
        "всех 15 000 запросов: дополнительный приоритет доказанной "
        "эквивалентности полной задачи не активировался в итоговой выдаче. "
        "Math BM25 raw и notation имеют близкие агрегированные метрики, "
        "но отличаются тысячами списков: одинаковый средний Recall не "
        "означает одинаковые найденные документы.\n\n"
    )
    hard = results[results.tier == "hard"].set_index("system")
    text += (
        f"Math BM25 с сохранением нотации находит hard gold в top-10 у "
        f"{pct(hard.loc['math_bm25_notation', 'recall@10'])}% запросов, "
        f"E5-C — у {pct(hard.loc['e5_c', 'recall@10'])}%. "
        f"RRF снижает показатель до {pct(hard.loc['rrf_all', 'recall@10'])}%, "
        f"полный hybrid — до {pct(hard.loc['full_hybrid', 'recall@10'])}%. "
        f"Gold присутствует в фиксированном пуле 200 кандидатов у "
        f"{pct(hard.loc['full_hybrid', 'oracle_recall_candidates'])}% запросов: "
        "часть ошибок вызвана отсутствием gold в пуле, а остальные — его положением "
        "после fusion/reranking. 2 738 запросов спасает sparse при провале E5-C, "
        "только 46 — E5-C при провале sparse. Это наблюдение на данном релизе, "
        "а не оценка причинной полезности отдельного признака.\n\n"
    )
    text += "## Сгенерированные near misses\n\n"
    near_rows = [
        [
            row.system,
            str(row.same_family_near_miss_top1),
            str(row.same_family_near_miss_top10),
            str(row.other_known_equivalent_top1),
            str(row.hard_misses),
            str(row.hard_misses_with_near_miss_top10),
        ]
        for row in near_miss.itertuples()
    ]
    text += (
        md_table(
            [
                "Система",
                "Near miss top-1",
                "Near miss в top-10",
                "Другой известный эквивалент top-1",
                "Hard gold вне top-10",
                "Из них near miss в top-10",
            ],
            near_rows,
        )
        + "\n\n"
    )
    text += (
        "Near miss здесь распознан **только после ранжирования** по опубликованному "
        "суффиксу ID `query_id::nm::...` той же семьи. Эти ID не поступали в модель и "
        "не участвовали в tie-break. Семья и суффикс описывают процедуру генерации, "
        "а не независимую экспертную проверку неэквивалентности. Столбец другого известного "
        "эквивалента показывает easy/medium gold на первом месте при оценке hard: "
        "официальный hard qrel считает его отрицательным, дополнительный протокол — положительным.\n\n"
        "![Near misses и hard R@10](figures/final_near_misses.png)\n\n"
    )
    text += "## Длина условия, конструкции и парсер\n\n"
    for dimension, title in (
        ("length_quartile", "Длина"),
        ("parser_status", "Покрытие парсера"),
        ("construction_proxy", "Лексические прокси конструкций"),
    ):
        group = groups[
            (groups.dimension == dimension)
            & groups.system.isin(
                ("math_bm25_notation", "e5_c", "symbolic", "full_hybrid")
            )
        ]
        table_rows = [
            [row.group, row.system, str(row.queries), pct(row["recall@10"])]
            for _, row in group.iterrows()
        ]
        text += (
            f"### {title}\n\n"
            + md_table(["Группа", "Модель", "N", "Hard R@10, %"], table_rows)
            + "\n\n"
        )
    text += (
        "Группы длины содержат по 3 750 запросов. Парсер проверяет синтаксис выделенных формул: "
        "`fully_parsed` означает, что все выделенные формулы поддержаны, `partly_parsed` — только часть, "
        "`none_supported` — ни одна. Это не оценка семантической корректности. "
        "Математические конструкции определены пересекающимися регулярными выражениями "
        "по тексту (например, `\\frac`, `^`, геометрические слова); они не являются "
        "экспертной классификацией.\n\n"
    )
    text += (
        "![Hard Recall@10 по длине](figures/final_by_length.png)\n\n"
        "![Hard Recall@10 по покрытию парсера](figures/final_by_parser_status.png)\n\n"
        "![Hard Recall@10 по прокси конструкций](figures/final_by_construction.png)\n\n"
    )
    text += "## Реальные примеры выдачи\n\n"
    text += (
        "`apm_0e71f2`: Math BM25 ставит hard gold на 5-е место, RRF — на 26-е, "
        "полный hybrid — на 80-е; top-1 гибрида относится к другой задаче. "
        "`arg_2002_ff5de2`: Symbolic ставит gold первым, RRF — 19-м, "
        "а CatBoost поднимает его на 3-е место. `apm_1990_c222d1`: RRF "
        "находит gold на 9-м месте, reranker опускает на 42-е, предпочитая "
        "лексически близкий вариант. `rus_2019_d99efd`: top-1 гибрида "
        "почти повторяет исходный текст, но помечен как near miss; hard gold "
        "не входит в top-100. Это согласуется с переносом обученного на "
        "контролируемой алгебре CatBoost на иные типы олимпиадных задач, "
        "но без экспертного разбора нельзя установить единственную причину "
        "ошибки для каждой пары.\n\n"
    )
    for _, row in examples.iterrows():
        text += (
            f"### {row['category']} · `{row['query_id']}`\n\n"
            f"- Запрос: {excerpt(row['query_text'])}\n"
            f"- Hard gold (`{row['hard_gold_id']}`): {excerpt(row['hard_gold_text'])}\n"
            f"- Hard gold rank: Math BM25 {row['math_bm25_notation_hard_rank']}, "
            f"E5-C {row['e5_c_hard_rank']}, Symbolic {row['symbolic_hard_rank']}, "
            f"RRF {row['rrf_all_hard_rank']}, Hybrid {row['full_hybrid_hard_rank']} "
            "(0 = вне top-100).\n"
            f"- Top-1 полного hybrid: {excerpt(row['full_hybrid_top1_text'])}\n\n"
        )
    text += (
        "Примеры выбраны детерминированно по первым двум query ID в каждой группе, а не для "
        "максимального эффекта. Полные тексты и все top-1 доступны в `final_error_examples.csv`; "
        "все индивидуальные метрики — в `final_per_query/`. Неподтверждённые 152 реальные пары "
        "этапа 6 не использовались как экспертные qrels.\n"
    )
    (REPORTS / "error_analysis.md").write_text(text, encoding="utf-8")


def write_final_report(
    results: pd.DataFrame,
    ablation: pd.DataFrame,
    verdicts: dict[str, str],
    counts: dict,
) -> None:
    systems = list(results.system.drop_duplicates())
    hard = results[results.tier == "hard"].set_index("system")
    easy = results[results.tier == "easy"].set_index("system")
    medium = results[results.tier == "medium"].set_index("system")
    metric_rows = [
        [
            name,
            pct(easy.loc[name, "recall@10"]),
            pct(medium.loc[name, "recall@10"]),
            pct(hard.loc[name, "recall@1"]),
            pct(hard.loc[name, "recall@5"]),
            pct(hard.loc[name, "recall@10"]),
            pct(hard.loc[name, "recall@100"]),
            pct(hard.loc[name, "mrr@10"]),
            pct(hard.loc[name, "ndcg@10"]),
        ]
        for name in systems
    ]
    performance = [
        [
            name,
            number(hard.loc[name, "latency_p50_ms"]),
            number(hard.loc[name, "latency_p95_ms"]),
            number(hard.loc[name, "batch_throughput_qps"]),
            number(hard.loc[name, "build_seconds"]),
            number(hard.loc[name, "index_bytes"] / 2**20, 1),
            number(hard.loc[name, "peak_rss_mb"], 1),
            number(hard.loc[name, "peak_vram_mb"], 1),
        ]
        for name in systems
    ]
    dense_diagnostics = []
    for name in ("frozen_e5", "e5_a", "e5_b", "e5_c"):
        summary_path = ROOT / "data/final_benchmark/official/summaries" / f"{name}.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        dense_diagnostics.append(
            [
                name,
                str(summary["batch_throughput_sample_queries"]),
                str(summary["batch_sequential_rank_mismatches"]),
                number(summary["encode_p50_ms"]),
                number(summary["search_p50_ms"]),
            ]
        )
    ablation_rows = [
        [row.treatment, row.control, row_ci(row)]
        for _, row in ablation[
            (ablation.tier == "hard") & (ablation.metric == "recall@10")
        ].iterrows()
    ]
    diagnostics = [
        [
            name,
            pct(hard.loc[name, "any_equivalent_hit@10"]),
            pct(hard.loc[name, "any_equivalent_recall@10"]),
            pct(hard.loc[name, "oracle_recall_candidates"]),
        ]
        for name in systems
    ]
    best = hard["recall@10"].idxmax()
    freeze = json.loads(
        (REPORTS / "final_experiment_manifest.json").read_text(encoding="utf-8")
    )
    metrics_manifest = json.loads(
        (REPORTS / "final_metrics_manifest.json").read_text(encoding="utf-8")
    )
    text = f"""# Этап 9: официальная оценка MathRank

**Итог:** на полном MathNet-Retrieve revision `{freeze["benchmark_revision"]}` с 117 088 документами и 15 000 запросами оценены все 15 заранее зафиксированных конфигураций. Лучший hard Recall@10 в этом эксперименте: **{best} — {pct(hard.loc[best, "recall@10"])}%**. Это вывод о данном релизе теста и опубликованных qrels, без претензии на экспертную полноту меток или SOTA.

## Фиксация и изоляция теста

Исходный манифест эксперимента создан до официального поиска; текущий `reports/final_experiment_manifest.json` — документированная техническая версия freeze `{freeze["freeze_id"]}` до открытия qrels. Он фиксирует SHA-256 исходных файлов, E5-A/B/C, CatBoost, кода, конфигурации и версии зависимостей. Все модели индексировали **один** общий корпус. Оригинальные ID документов заменены непрозрачными хешами внутри поиска и tie-break; восстановлены только при сохранении выдачи. Ни qrels, ни уровень сложности, ни ID семейства не входили в retrieval. Выдачи top-100 для всех 15 систем и фиксированный пул кандидатов сохранены и проверены до первого чтения qrels. SHA-256 итоговых результатов: `{metrics_manifest["outputs_sha256"]["final_results.csv"]}`. Данные и веса не добавлены в Git.

До открытия qrels были оформлены три технические поправки freeze: обработка исключения SymPy, одноразовый разбор документов для признаков и векторное вычисление тех же разреженных скалярных произведений. Параметры, модели и критерии не менялись; сохранённые блоки проверены побайтно. Аудит: [SymPy](final_freeze_amendment.md), [разбор документов](final_freeze_amendment_eager.md), [TF-IDF](final_freeze_amendment_sparse_dot.md).

## Основные результаты

Значения в процентах. Для каждого уровня использована **та же** выдача каждого запроса, оцененная по одному официальному gold этого уровня. Главная заранее выбранная метрика гипотез — hard R@10.

"""
    text += (
        md_table(
            [
                "Система",
                "Easy R@10",
                "Medium R@10",
                "Hard R@1",
                "Hard R@5",
                "Hard R@10",
                "Hard R@100",
                "Hard MRR@10",
                "Hard NDCG@10",
            ],
            metric_rows,
        )
        + "\n\n"
    )
    text += (
        "![Качество по трём уровням](figures/final_quality_heatmap.png)\n\n"
        "![Все системы на hard](figures/final_hard_quality.png)\n\n"
    )
    text += "## Дополнительный протокол трёх эквивалентов и кандидаты\n\n"
    text += (
        "Здесь три известных эквивалента считаются тремя релевантными документами. "
        "Any-equivalent Hit@K = попадание любого, Any-equivalent Recall@K = доля найденных из трёх. "
        "Этот диагностический протокол **не** смешивается с официальным Recall@K для одного qrel. "
        "Oracle Recall кандидатов относится к фиксированному пулу 200 документов, общему для RRF и всех CatBoost.\n\n"
    )
    text += (
        md_table(
            ["Система", "Any Hit@10", "Any Recall@10", "Oracle candidates"], diagnostics
        )
        + "\n\n"
    )
    text += "## Статистика и ablation\n\n"
    text += (
        "Различия рассчитаны попарно по тем же 15 000 query ID; 95% интервалы — "
        "10 000 bootstrap повторов с фиксированным seed. Easy, medium и hard разделяют запросы "
        "и не трактуются как независимые 45 000 наблюдений. Ниже hard R@10; полный CSV также "
        "содержит R@1 и MRR@10 для каждого уровня.\n\n"
    )
    text += (
        md_table(["Система", "Контроль", "Δ hard R@10 (95% CI)"], ablation_rows)
        + "\n\n"
    )
    text += (
        "![Парные интервалы](figures/final_ablation_ci.png)\n\n"
        "По отдельности представлены вклад математической токенизации, нормализации, "
        "fine-tuning, hard negatives, Symbolic, RRF, CatBoost и математических признаков. "
        "Ablation ранжировщиков сохраняет один и тот же пул кандидатов. "
        "Подробные решения по заранее заданным критериям H1–H5: "
        "[hypotheses_summary.md](hypotheses_summary.md).\n\n"
    )
    text += "## Задержка и ресурсы\n\n"
    text += (
        "P50/P95 — последовательные запросы; у составного pipeline это сумма измерений "
        "источников и последующих стадий, то есть оценка последовательного end-to-end времени. "
        "Dense batch throughput измерен отдельно на 512 запросах; не следует выводить его из P50. "
        "Память — наблюдаемый пик RSS и PyTorch VRAM/XPU allocation в последовательных "
        "фазах, а не гарантированный верхний предел одновременно загруженного сервиса. "
        "Для одиночных моделей размер индекса — сохранённый индекс "
        "или векторы. У RRF указан ноль дополнительных байтов; у CatBoost — только "
        "дополнительные признаки и веса ранжировщика, без повторного суммирования "
        "общих индексов источников.\n\n"
    )
    text += (
        md_table(
            [
                "Система",
                "P50 ms",
                "P95 ms",
                "Batch q/s",
                "Build s",
                "Index MiB",
                "Peak RSS MiB",
                "Peak VRAM MiB",
            ],
            performance,
        )
        + "\n\n"
    )
    text += (
        "Для dense отдельно измерены кодирование и точный поиск. Пакетное кодирование "
        "может дать немного другую численную выдачу из-за padding/float операций; "
        "официальные результаты всегда основаны на сохранённой последовательной выдаче. "
        "Счётчик изменённых выдач ниже учитывает любое изменение порядка полного top-100, "
        "включая его хвост, и не является расхождением метрик.\n\n"
    )
    text += (
        md_table(
            [
                "Dense",
                "Пакетных запросов",
                "Изменённый top-100",
                "P50 encode ms",
                "P50 FAISS ms",
            ],
            dense_diagnostics,
        )
        + "\n\n"
    )
    text += "![Качество и задержка](figures/final_quality_latency.png)\n\n"
    text += "## Ошибки и ограничения разметки\n\n"
    text += (
        f"На hard из 15 000 запросов Symbolic спасает {counts['symbolic_rescues_both']} случаев, "
        f"когда E5-C и Math BM25 не нашли gold в top-10; полный hybrid теряет gold, "
        f"найденный хотя бы одним компонентом, в {counts['hybrid_loses_to_component']} случаях. "
        "Длины, типы маркеров, покрытие парсера, причины ошибок reranker и реальные тексты "
        "сохранены в [error_analysis.md](error_analysis.md). Совпадение отдельной формулы не "
        "доказывает эквивалентность задачи. В published qrels могут отсутствовать другие "
        "действительно релевантные документы.\n\n"
    )
    text += "## Сравнение с опубликованными результатами\n\n"
    paper = [
        [
            "Статья MathNet, Table 4",
            "10 000 anchor problems",
            "корпус статьи (40k synthetic + anchors)",
            "Qwen3-embedding-4B",
            "Overall R@1 4.96%, R@5 64.95%",
            "Другой релиз и протокол; прямой рейтинг невозможен",
        ],
        [
            "Статья MathNet, Table 4",
            "10 000 anchor problems",
            "корпус статьи (40k synthetic + anchors)",
            "Gemini-embedding-001",
            "Overall R@1 4.83%, R@5 68.88%",
            "Другой релиз и протокол; прямой рейтинг невозможен",
        ],
        [
            "Карточка MathNet-Retrieve",
            "15 000 запросов",
            "117 088 документов, общий корпус",
            "Qwen3-embedding-4B",
            "Easy R@1/R@5 14.8/83.5%; hard 0.0/8.4%",
            "Тот же релиз, но модель, код и условия инференса не воспроизведены нами",
        ],
        [
            "Карточка MathNet-Retrieve",
            "15 000 запросов",
            "117 088 документов, общий корпус",
            "Gemini-embedding-001",
            "Easy R@1/R@5 11.4/90.7%; hard 0.0/9.3%",
            "Тот же релиз, но модель, код и условия инференса не воспроизведены нами",
        ],
        [
            "MathRank, этот запуск",
            "15 000 запросов",
            "117 088 документов, общий корпус",
            best,
            f"Hard R@1/R@5 {pct(hard.loc[best, 'recall@1'])}/{pct(hard.loc[best, 'recall@5'])}%",
            "Наш сохранённый top-100; сравнение с опубликованной карточкой только ориентировочное",
        ],
    ]
    text += (
        md_table(
            [
                "Источник",
                "Версия бенчмарка",
                "Корпус",
                "Модель",
                "Метрики",
                "Ограничение",
            ],
            paper,
        )
        + "\n\n"
    )
    text += (
        "[Статья MathNet, Table 4](https://mathnet.mit.edu/paper.pdf) описывает выборку "
        "10 000 anchors, а [карточка опубликованного набора](https://huggingface.co/datasets/ShadenA/MathNet-Retrieve/blob/main/README.md) "
        "описывает релиз 15 000/117 088. Числа статьи нельзя вычитать из наших как парные "
        "разности. Карточка предупреждает: эквиваленты и near misses сгенерированы LLM и "
        "проверены автоматически, малая доля меток может быть ошибочной; исходные задачи "
        "могли встречаться в предобучении. Это не независимая экспертная разметка всех отношений. "
        "Заявления о SOTA не делаются.\n\n"
    )
    text += """## Ограничения интерпретации

- У каждого официального уровня один gold на запрос; два других известных эквивалента в стандартной метрике считаются нерелевантными. Неразмеченные истинные эквиваленты возможны.
- Релиз 15 000/117 088 содержит LLM-сгенерированные, машинно проверенные преобразования. Проверка не эквивалентна независимой экспертной оценке всех пар и всех near misses.
- E5-A/B/C обучались по одному seed на контролируемых алгебраических примерах. Парный bootstrap по запросам не оценивает разброс между запусками обучения или доменный сдвиг на другие источники задач.
- Условия теста частично зависят от того, какие исходные олимпиадные задачи встречались в предобучении базовых энкодеров. Это не проверялось индивидуально.
- Покрытие парсера и конструкции анализируются по выделенным формулам и текстовым прокси; наличие общей формулы не доказывает тождество математических задач.
- Латентность гибрида оценена суммой последовательных стадий на одном ПК; пиковая память отдельных фаз не равна требованию к постоянно загруженному сервису. Дополнительные BGE-M3 и Qwen3-Embedding-0.6B не входили в замороженный запуск.

"""
    text += "## Воспроизведение\n\n"
    text += """```powershell
python -m pip install -e ".[test,dense,ranking]"
python scripts/freeze_final_benchmark.py  # сверяет существующий freeze; не меняет параметры
python scripts/run_final_benchmark.py --official
python scripts/analyze_final_results.py
python scripts/build_final_figures.py
python scripts/write_final_reports.py
python scripts/build_final_notebook.py
python -m pytest -q
```

Ранжирования, кеш embeddings, индексы и фиксированный пул кандидатов находятся в `data/final_benchmark/official/` и исключены из Git; они возобновляемы по chunks с SHA-256. Итоговый манифест `final_metrics_manifest.json` связывает freeze, сохранённые выдачи, qrels и отчётные CSV. Полный эксперимент может занимать много часов. Frozen E5, E5-A/B/C и CatBoost не обучались и не перенастраивались по официальному тесту. Дополнительные BGE-M3 и Qwen3-Embedding-0.6B не вошли в замороженный список из-за ограниченного локального бюджета Intel Arc A380 и RAM. Выводы ограничены одним официальным релизом, одним training seed и неполной машинной разметкой.
`final_reporting_manifest.json` дополнительно фиксирует SHA-256 графиков, трёх отчётов, скриптов постобработки и выполненного ноутбука.
"""
    (REPORTS / "final_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    required = (
        "final_results.csv",
        "final_ablation.csv",
        "final_error_groups.csv",
        "final_error_examples.csv",
        "final_error_case_counts.json",
        "final_h5_diagnostic.json",
        "final_metrics_manifest.json",
        "final_near_miss.csv",
        "final_ranking_differences.csv",
    )
    missing = [item for item in required if not (REPORTS / item).exists()]
    if missing:
        raise FileNotFoundError(
            f"Run sealed evaluation and figure analysis first: {missing}"
        )
    results = pd.read_csv(REPORTS / "final_results.csv")
    ablation = pd.read_csv(REPORTS / "final_ablation.csv")
    groups = pd.read_csv(REPORTS / "final_error_groups.csv")
    examples = pd.read_csv(REPORTS / "final_error_examples.csv")
    near_miss = pd.read_csv(REPORTS / "final_near_miss.csv")
    ranking_differences = pd.read_csv(REPORTS / "final_ranking_differences.csv")
    counts = json.loads(
        (REPORTS / "final_error_case_counts.json").read_text(encoding="utf-8")
    )
    diagnostic = json.loads(
        (REPORTS / "final_h5_diagnostic.json").read_text(encoding="utf-8")
    )
    verdicts = write_hypotheses(results, ablation, diagnostic)
    write_error_analysis(
        results, groups, examples, counts, near_miss, ranking_differences
    )
    write_final_report(results, ablation, verdicts, counts)
    files = [
        REPORTS / name
        for name in (
            "final_report.md",
            "error_analysis.md",
            "hypotheses_summary.md",
            "final_error_groups.csv",
            "final_error_examples.csv",
            "final_near_miss.csv",
            "final_ranking_differences.csv",
        )
    ]
    files.extend(sorted((REPORTS / "figures").glob("final_*.png")))
    scripts = [
        ROOT / "scripts" / name
        for name in (
            "build_final_figures.py",
            "write_final_reports.py",
            "build_final_notebook.py",
        )
    ]
    manifest = {
        "freeze_id": json.loads(
            (REPORTS / "final_experiment_manifest.json").read_text(encoding="utf-8")
        )["freeze_id"],
        "metrics_manifest_sha256": sha256(REPORTS / "final_metrics_manifest.json"),
        "report_files_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in files
        },
        "report_scripts_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in scripts
        },
    }
    (REPORTS / "final_reporting_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Wrote final_report.md, error_analysis.md, hypotheses_summary.md")


if __name__ == "__main__":
    main()
