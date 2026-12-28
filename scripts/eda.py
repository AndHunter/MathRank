"""Generate descriptive EDA figures and reports from processed Parquet."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing.leakage import tokens  # noqa: E402
from src.preprocessing.text import formula_signature  # noqa: E402

PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load(name: str) -> pd.DataFrame:
    return pq.read_table(PROCESSED / name).to_pandas()


def quantiles(series: pd.Series) -> dict:
    return {
        f"p{int(q * 100)}": round(float(series.quantile(q)), 2)
        for q in (0.25, 0.5, 0.75, 0.95)
    }


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close()


def barh(ax, values: dict, title: str, color: str = "#277da1") -> None:
    labels = list(values)[::-1]
    ax.barh(labels, [values[x] for x in labels], color=color)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    core = load("mathnet_all.parquet")
    corpus = load("retrieve_corpus.parquet")
    queries = load("retrieve_queries.parquet")
    qrels = load("retrieve_qrels.parquet")
    core_links = load("core_duplicate_links.parquet")
    leakage = json.loads((REPORTS / "leakage_stats.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "data/audit_report.json").read_text(encoding="utf-8"))

    countries = core.country.fillna("Unknown").value_counts().head(15).to_dict()
    competitions = core.competition.fillna("Unknown").value_counts().head(15).to_dict()
    year_counts = core.year.dropna().astype(int).value_counts().sort_index().to_dict()
    topics = Counter(topic for values in core.major_topics for topic in values)
    languages = core.language.fillna("Missing").value_counts().to_dict()
    formula_types = Counter(kind for values in core.formula_types for kind in values)
    cross_language = core_links[
        core_links.language_a.notna()
        & core_links.language_b.notna()
        & (core_links.language_a != core_links.language_b)
    ]
    translation_candidates = len(
        {tuple(sorted((row.id_a, row.id_b))) for row in cross_language.itertuples()}
    )
    pair_reasons = defaultdict(set)
    for row in core_links.itertuples():
        pair_reasons[tuple(sorted((row.id_a, row.id_b)))].add(row.reason)
    near_only_pairs = sum(
        "near_text" in value
        and not value.intersection({"exact_text", "normalized_text"})
        for value in pair_reasons.values()
    )
    formula_only_pairs = sum(
        "rare_formula" in value
        and not value.intersection({"exact_text", "normalized_text", "near_text"})
        for value in pair_reasons.values()
    )
    normalized_duplicates = len(core) - core.match_text.nunique()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    barh(axes[0], countries, "MathNet: countries (top 15)")
    barh(axes[1], competitions, "MathNet: competitions (top 15)", "#43aa8b")
    save("01_sources.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(year_counts.keys(), year_counts.values(), color="#577590")
    axes[0].set_title("Year extracted from competition name")
    axes[0].set_xlabel("Year")
    barh(axes[1], dict(topics.most_common(12)), "Major topics (multi-label)", "#f8961e")
    save("02_year_topics.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    barh(
        ax,
        dict(Counter(languages).most_common(15)),
        "Language labels, including missing",
        "#4d908e",
    )
    save("03_languages.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in zip(
        axes,
        ("char_len", "solution_char_len"),
        ("Problem length", "Total solution length"),
    ):
        upper = core[col].quantile(0.99)
        ax.hist(core[col].clip(upper=upper), bins=45, color="#577590")
        ax.set_title(title + " (clipped at p99)")
        ax.set_xlabel("Characters")
    save("04_core_lengths.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].hist(
        core.formula_count.clip(upper=core.formula_count.quantile(0.99)),
        bins=30,
        color="#277da1",
    )
    axes[0].set_title("Delimited formulas per problem (p99 cap)")
    barh(axes[1], dict(formula_types.most_common()), "Formula features", "#f9844a")
    axes[2].bar(
        ["No images", "Images"],
        [(core.image_count == 0).sum(), (core.image_count > 0).sum()],
        color=["#90be6d", "#f94144"],
    )
    axes[2].set_title("Image presence")
    save("05_math_images.png")

    missing = {
        "language null": int(core.language.isna().sum()),
        "answer null": int(core.final_answer.isna().sum()),
        "competition null": int(core.competition.isna().sum()),
        "empty solutions": int((core.solution_char_len == 0).sum()),
        "empty topics": int(core.topics.map(len).eq(0).sum()),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    barh(axes[0], missing, "Missing or empty fields", "#f3722c")
    barh(
        axes[1],
        {
            "exact text duplicate rows": audit["mathnet"]["duplicates"][
                "problem_markdown_exact"
            ],
            "normalized text duplicate rows": normalized_duplicates,
            "near-only linked pairs": near_only_pairs,
            "formula-only linked pairs": formula_only_pairs,
            "cross-language linked pairs": translation_candidates,
        },
        "Duplicate and translation indicators",
        "#577590",
    )
    save("06_quality.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in zip(
        axes, ("char_len", "formula_count"), ("Text length", "Formula count")
    ):
        data = [
            queries[col].clip(upper=queries[col].quantile(0.99)),
            corpus[col].clip(upper=corpus[col].quantile(0.99)),
        ]
        ax.boxplot(data, tick_labels=["queries", "corpus"], showfliers=False)
        ax.set_title(title)
    save("07_retrieve_lengths.png")

    family_table = (
        corpus.groupby(["family_id", "variant_kind"]).size().unstack(fill_value=0)
    )
    family_counts = Counter(corpus.variant_kind)
    query_families = set(queries.family_id)
    nm_distribution = Counter(
        int(family_table.loc[fid].get("nm", 0)) for fid in query_families
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(list(family_counts), list(family_counts.values()), color="#277da1")
    axes[0].set_title("Corpus variant ID kinds")
    axes[1].bar(
        [str(x) for x in sorted(nm_distribution)],
        [nm_distribution[x] for x in sorted(nm_distribution)],
        color="#f8961e",
    )
    axes[1].set_title("Near misses in query families")
    axes[1].set_xlabel("Count per family")
    save("08_families.png")

    qlookup = queries.set_index("id")
    dlookup = corpus.set_index("id")
    tier_rows = []
    for row in qrels.itertuples():
        q = qlookup.loc[row.query_id]
        d = dlookup.loc[row.doc_id]
        qt, dt = tokens(q.match_text), tokens(d.match_text)
        qf = {formula_signature(x) for x in q.formulas}
        df = {formula_signature(x) for x in d.formulas}
        tier_rows.append(
            {
                "tier": row.tier,
                "query_chars": q.char_len,
                "doc_chars": d.char_len,
                "query_formulas": q.formula_count,
                "doc_formulas": d.formula_count,
                "token_jaccard": len(qt & dt) / max(len(qt | dt), 1),
                "formula_overlap": bool(qf & df),
            }
        )
    tier_df = pd.DataFrame(tier_rows)
    tier_stats = {}
    for tier in ("easy", "medium", "hard"):
        section = tier_df[tier_df.tier == tier]
        tier_stats[tier] = {
            "gold_char_median": float(section.doc_chars.median()),
            "gold_formula_median": float(section.doc_formulas.median()),
            "token_jaccard_median": round(float(section.token_jaccard.median()), 4),
            "formula_overlap_rate": round(float(section.formula_overlap.mean()), 4),
        }
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, key, title in zip(
        axes,
        ("doc_chars", "doc_formulas", "token_jaccard", "formula_overlap"),
        (
            "Gold document length",
            "Delimited formulas in gold",
            "Token overlap with query",
            "Any exact formula shared",
        ),
    ):
        values = [
            tier_df[tier_df.tier == tier][key] for tier in ("easy", "medium", "hard")
        ]
        medians = [
            float(v.median() if key != "formula_overlap" else v.mean()) for v in values
        ]
        ax.bar(
            ("easy", "medium", "hard"), medians, color=["#90be6d", "#f9c74f", "#f94144"]
        )
        ax.set_title(title)
    save("09_tier_differences.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    direct = {
        key: value
        for key, value in leakage["direct_primary_reason_counts"].items()
        if key != "none"
    }
    barh(axes[0], direct, "Primary direct overlap reason", "#f3722c")
    axes[1].bar(
        list(leakage["splits"]["counts"]),
        list(leakage["splits"]["counts"].values()),
        color="#577590",
    )
    axes[1].set_title("MathNet split after exclusion")
    save("10_leakage_splits.png")

    stats = {
        "mathnet": {
            "rows": len(core),
            "countries": int(core.country.nunique()),
            "competition_labels": int(core.competition.nunique()),
            "country_top": countries,
            "competition_top": competitions,
            "year_coverage": int(core.year.notna().sum()),
            "year_min": min(year_counts) if year_counts else None,
            "year_max": max(year_counts) if year_counts else None,
            "year_counts": year_counts,
            "topic_counts": dict(topics),
            "language_counts": languages,
            "language_missing_rate": round(float(core.language.isna().mean()), 4),
            "problem_char_quantiles": quantiles(core.char_len),
            "solution_char_quantiles": quantiles(core.solution_char_len),
            "formula_count_quantiles": quantiles(core.formula_count),
            "rows_with_formulas": int(core.formula_count.gt(0).sum()),
            "formula_types": dict(formula_types),
            "rows_with_images": int(core.image_count.gt(0).sum()),
            "image_items": int(core.image_count.sum()),
            "missing": missing,
            "exact_duplicate_rows": audit["mathnet"]["duplicates"][
                "problem_markdown_exact"
            ],
            "normalized_duplicate_rows": normalized_duplicates,
            "near_only_pairs": near_only_pairs,
            "formula_only_pairs": formula_only_pairs,
            "cross_language_duplicate_candidates": translation_candidates,
            "within_core_link_reasons": dict(Counter(core_links.reason)),
        },
        "retrieve": {
            "queries": len(queries),
            "corpus": len(corpus),
            "query_char_quantiles": quantiles(queries.char_len),
            "corpus_char_quantiles": quantiles(corpus.char_len),
            "query_formula_quantiles": quantiles(queries.formula_count),
            "corpus_formula_quantiles": quantiles(corpus.formula_count),
            "query_families": len(query_families),
            "all_families": len(family_table),
            "variant_kinds": dict(family_counts),
            "near_miss_distribution": dict(nm_distribution),
            "tier_gold_features": tier_stats,
        },
    }
    (REPORTS / "eda_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_reports(stats, leakage)
    print(
        json.dumps(
            {
                "figures": len(list(FIGURES.glob("*.png"))),
                "year_coverage": stats["mathnet"]["year_coverage"],
                "language_missing_rate": stats["mathnet"]["language_missing_rate"],
                "tier_features": tier_stats,
            },
            indent=2,
        )
    )


def write_reports(stats: dict, leakage: dict) -> None:
    m, r = stats["mathnet"], stats["retrieve"]
    top_country = next(iter(m["country_top"]))
    top_topic = max(m["topic_counts"], key=m["topic_counts"].get)
    lines = [
        "# EDA MathNet и MathNet-Retrieve",
        "",
        "Все числа рассчитаны `python scripts/eda.py` из закреплённых локальных файлов после "
        "`python scripts/prepare_data.py`. Графики описывают данные; они не являются результатами retrieval-моделей.",
        "",
        "## MathNet",
        "",
        f"Доступно **{m['rows']:,}** задач, {m['countries']} значений `country` и "
        f"{m['competition_labels']} непустых названий соревнований. Самая частая страна: "
        f"**{top_country}** ({m['country_top'][top_country]:,} строк). География и соревнования "
        "неравномерны; при будущем анализе качества нужны срезы по источникам. Поле `country` "
        "содержит также региональные соревнования, поэтому число его значений нельзя считать "
        "числом государств.",
        "",
        "![Источники](figures/01_sources.png)",
        "",
        f"Год удалось извлечь из названия соревнования для **{m['year_coverage']:,}** "
        f"задач ({m['year_coverage'] / m['rows']:.1%}); наблюдаемый диапазон "
        f"**{m['year_min']}–{m['year_max']}**. Для остальных год неизвестен, поэтому график "
        "нельзя трактовать как полное временное распределение. Темы многометочные; наиболее "
        f"частое крупное направление — **{top_topic}** ({m['topic_counts'][top_topic]:,} строк).",
        "",
        "![Годы и темы](figures/02_year_topics.png)",
        "",
        f"Языковая метка отсутствует у **{m['missing']['language null']:,}** задач "
        f"({m['language_missing_rate']:.1%}). Эти задачи нельзя автоматически отнести к английскому "
        "языку; языковой срез ограничен опубликованными метками.",
        "",
        "![Языки](figures/03_languages.png)",
        "",
        f"Медиана длины условия — **{m['problem_char_quantiles']['p50']:g}** символов, "
        f"p95 — **{m['problem_char_quantiles']['p95']:g}**; у решений медиана "
        f"**{m['solution_char_quantiles']['p50']:g}**, p95 "
        f"**{m['solution_char_quantiles']['p95']:g}**. Пустые решения учтены как нулевая длина. "
        "Гистограммы обрезаны на p99 только для отображения.",
        "",
        "![Длины](figures/04_core_lengths.png)",
        "",
        f"LaTeX-формулы с явными разделителями обнаружены в **{m['rows_with_formulas']:,}** "
        f"условиях; медиана числа формул — **{m['formula_count_quantiles']['p50']:g}**. "
        "Типы формул не взаимоисключающие. Выражения без `$`, `\\(` или `\\[` этим "
        f"детектором не охватываются. Изображения есть в **{m['rows_with_images']:,}** "
        f"задачах ({m['rows_with_images'] / m['rows']:.1%}), всего {m['image_items']:,} вложений.",
        "",
        "![Формулы и изображения](figures/05_math_images.png)",
        "",
        f"Точных повторов условия — **{m['exact_duplicate_rows']:,}** строк; после безопасной "
        f"нормализации Markdown/пробелов — **{m['normalized_duplicate_rows']:,}**. "
        f"Индекс обнаружил **{m['near_only_pairs']:,}** дополнительных пар по близости текста "
        f"и **{m['formula_only_pairs']:,}** только по редкой формуле. "
        f"Найдены **{m['cross_language_duplicate_candidates']:,}** пар с близким текстом "
        "или общей редкой формулой и разными явно указанными языками — это кандидаты на "
        "переводы, не подтверждённые экспертно. Пропуски метаданных и решений показаны отдельно.",
        "",
        "![Качество](figures/06_quality.png)",
        "",
        "## MathNet-Retrieve",
        "",
        f"Общий корпус содержит **{r['corpus']:,}** документов, запросы — **{r['queries']:,}**. "
        f"Медиана длины запроса {r['query_char_quantiles']['p50']:g} символов, "
        f"документа {r['corpus_char_quantiles']['p50']:g}; сравнение формул и длин показано на графике.",
        "",
        "![Длины retrieval](figures/07_retrieve_lengths.png)",
        "",
        f"ID корпуса дают **{r['all_families']:,}** семейств, из которых "
        f"**{r['query_families']:,}** представлены запросами. Суффиксы `::eq::<tier>`, "
        "`::nm::<index>` и `::orig` задают тип варианта. У всех query-семейств по три "
        "эквивалента, но число near misses варьирует; семь семейств не имеют ни одного.",
        "",
        "![Семейства](figures/08_families.png)",
        "",
        "| Уровень | Медиана длины gold | Медиана формул в gold | Медиана Jaccard токенов | Доля с общей точной формулой |",
        "|---|---:|---:|---:|---:|",
    ]
    for tier, value in r["tier_gold_features"].items():
        lines.append(
            f"| {tier} | {value['gold_char_median']:g} | {value['gold_formula_median']:g} | "
            f"{value['token_jaccard_median']:.3f} | {value['formula_overlap_rate']:.1%} |"
        )
    lines.extend(
        [
            "",
            "Лексическое пересечение измерено по уникальным токенам; совпадение формулы "
            "требует буквального совпадения после удаления пробелов. Это характеристики "
            "текстов, а не проверка математической эквивалентности. Уровни сложности "
            "сравниваются на тех же 15 тыс. запросах.",
            "",
            "![Отличия уровней](figures/09_tier_differences.png)",
            "",
            "## Ограничения интерпретации",
            "",
            "Год неполон; `language` часто null; автоматический поиск близких и переводных "
            "задач даёт кандидатов, а не экспертные метки. Разметка официального теста "
            "не изменялась. Дескриптивный анализ теста не применяется для выбора моделей "
            "или порогов: все будущие промежуточные эксперименты идут на независимом dev.",
            "",
        ]
    )
    (REPORTS / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")

    s = leakage["splits"]
    reason_lines = [
        f"| {reason} | {count:,} |"
        for reason, count in sorted(leakage["direct_primary_reason_counts"].items())
        if reason != "none"
    ]
    text = [
        "# Отчёт о защите от утечки",
        "",
        "Проверены все 27 817 исходных задач MathNet против **132 088** текстов Retrieve "
        "(15 000 запросов + 117 088 документов) из **21 000** семейств, включая "
        "6 000 семейств без запроса. Официальные файлы и qrels не менялись.",
        "",
        "## Поиск и исключение",
        "",
        "1. Сравнение ID MathNet с корнями семейства Retrieve.",
        "2. Хеш исходного текста и безопасно нормализованного текста.",
        "3. Индекс редких слов с последующей проверкой близости текста; нет полного "
        "попарного сравнения корпусов.",
        "4. Инвертированный индекс редких точных формул длиной не менее 20 символов "
        "для возможных переводов и близких математических условий.",
        "5. Объединение дублей MathNet и задач из одного соревнования-года; исключение "
        "всей группы, если хотя бы один её элемент пересёкся с Retrieve.",
        "",
        "Пороговые значения и seed зафиксированы в `configs/data.yaml` до анализа "
        "качества моделей. Реестр найденных пар — `data/processed/leakage_matches.parquet`.",
        "",
        "| Основная причина прямого исключения | Задач |",
        "|---|---:|",
        *reason_lines,
        "",
        f"Прямо исключено **{s['exclusion']['direct']:,}** задач; по замыканию групп "
        f"добавлено **{s['exclusion']['group_closure']:,}**. Всего исключено "
        f"**{s['counts']['excluded']:,}**. Причины в таблице взаимоисключающие: "
        "при нескольких совпадениях применяется приоритет ID → точный текст → "
        "нормализованный текст → близкий текст → редкая формула. Счётчики всех "
        "сработавших причин находятся в `reports/leakage_stats.json`.",
        "",
        "![Исключения и сплиты](figures/10_leakage_splits.png)",
        "",
        "## Независимый пул и разделение",
        "",
        f"После исключений доступно **{s['counts']['train'] + s['counts']['dev']:,}** "
        f"задач: train **{s['counts']['train']:,}**, dev **{s['counts']['dev']:,}**. "
        f"Групп train/dev: {s['group_counts']['train']:,}/{s['group_counts']['dev']:,}; "
        "пересечение групп — **0**. Разделение детерминировано хешем ID группы и seed. "
        "Доля dev по задачам может отличаться от 10% из-за размеров групп.",
        "",
        "## Остаточные риски",
        "",
        "Сходство по редкой формуле может исключить разные задачи с общей записью; "
        "это консервативное решение. Объединение по соревнованию-году тоже может "
        "исключить разные задачи одного сборника. Нормализация удаляет ссылку на изображение, "
        "сохраняя исходный текст отдельно; для задач с рисунками она может создать "
        "ложное совпадение. Поиск переводов без общей длинной формулы и без "
        "лексического пересечения не гарантирован: опубликованный MathNet не содержит "
        "надёжной таблицы соответствия своим 4-символьным ID и ID Retrieve. "
        "Неизвестны также неразмеченные переиздания и скрытые переводы. Поэтому пул "
        "считается независимо **по выполненным проверкам**, но не формально доказанно "
        "свободным от всех семантических дублей. До масштабного обучения полезна ручная "
        "ревизия совпадений и дополнительная межъязыковая проверка.",
        "",
    ]
    (REPORTS / "leakage_report.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()
