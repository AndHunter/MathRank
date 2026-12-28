"""Create and execute the read-only Stage 9 evaluation notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/08_final_evaluation.ipynb"


def md(source: str):
    return nbformat.v4.new_markdown_cell(source)


def code(source: str):
    return nbformat.v4.new_code_cell(source)


def main() -> None:
    cells = [
        md("""# MathRank · этап 9: итоговый MathNet-Retrieve

Один общий корпус из 117 088 документов, 15 000 запросов и три набора официальных qrels. Системы, чекпоинты и настройки зафиксированы в `reports/final_experiment_manifest.json` **до** открытия qrels. Для всех уровней сложности использованы одни и те же сохранённые выдачи. Ноутбук читает результаты завершённой оценки; он не запускает retrieval и не подбирает параметры.

Официальные qrels содержат по одному положительному документу на запрос для каждого уровня. Дополнительные метрики по трём известным эквивалентам показаны отдельно. Ни одна положительная пара здесь не считается независимой экспертной разметкой всех математических отношений.
"""),
        code("""from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

root = Path.cwd()
if not (root / 'reports/final_results.csv').exists():
    root = root.parent
assert (root / 'reports/final_results.csv').exists()
results = pd.read_csv(root / 'reports/final_results.csv')
ablation = pd.read_csv(root / 'reports/final_ablation.csv')
groups = pd.read_csv(root / 'reports/final_error_groups.csv')
examples = pd.read_csv(root / 'reports/final_error_examples.csv')
near_miss = pd.read_csv(root / 'reports/final_near_miss.csv')
ranking_differences = pd.read_csv(root / 'reports/final_ranking_differences.csv')
freeze = json.loads((root / 'reports/final_experiment_manifest.json').read_text(encoding='utf-8'))
print('Freeze:', freeze['freeze_id'])
print('Rows:', len(results), 'systems:', results.system.nunique())
assert results.system.nunique() == 15
assert set(results.tier) == {'easy', 'medium', 'hard', 'mean_three_levels'}"""),
        md("""## Основные метрики

Главная заранее выбранная метрика для гипотез — Recall@10 на hard. Таблица ниже также показывает R@1, R@5, R@100, MRR@10 и NDCG@10. Значения из среднего по уровням не являются 45 000 независимыми наблюдениями: у трёх уровней общие запросы."""),
        code("""columns = ['system','tier','recall@1','recall@5','recall@10','recall@100','mrr@10','ndcg@10']
display(results.loc[results.tier.eq('hard'), columns].sort_values('recall@10', ascending=False).style.format(precision=4))
display(Image(filename=str(root / 'reports/figures/final_quality_heatmap.png')))"""),
        md("""## Дополнительный протокол трёх эквивалентов

Any-equivalent Hit@K равен единице, если найден хотя бы один из трёх известных документов. Any-equivalent Recall@K делит число найденных документов на три. Эти показатели не подменяют официальные R@K по одному qrel каждого уровня."""),
        code(
            """display(results.loc[results.tier.eq('hard'), ['system','any_equivalent_hit@10','any_equivalent_recall@10','oracle_recall_candidates']].style.format(precision=4))"""
        ),
        md("""## Парные различия и абляции

95% интервалы получены 10 000 парных bootstrap повторов по одним и тем же 15 000 query ID. Сравнение easy, medium и hard не предполагает независимости уровней. Bootstrap по запросам не оценивает разброс fine-tuning между seed: Stage 7 обучался с одним seed."""),
        code("""display(ablation.loc[ablation.tier.eq('hard') & ablation.metric.eq('recall@10'), ['comparison','treatment','control','difference','ci95_low','ci95_high']].style.format(precision=4))
display(Image(filename=str(root / 'reports/figures/final_ablation_ci.png')))"""),
        md("""## Стоимость поиска

P50/P95 измерены для последовательных запросов. У составных систем задержка — сумма измеренных времён последовательных компонентов и последующей стадии; это оценка полного последовательного pipeline. Batch throughput измерен для dense-энкодеров на фиксированной подвыборке запросов и не смешивается с latency."""),
        code("""performance = results.loc[results.tier.eq('hard'), ['system','latency_p50_ms','latency_p95_ms','batch_throughput_qps','build_seconds','index_bytes','peak_rss_mb','peak_vram_mb']]
display(performance.style.format(precision=2))
display(Image(filename=str(root / 'reports/figures/final_quality_latency.png')))
dense_diagnostics = pd.DataFrame([json.loads((root / 'data/final_benchmark/official/summaries' / f'{name}.json').read_text(encoding='utf-8')) for name in ['frozen_e5','e5_a','e5_b','e5_c']])
display(dense_diagnostics[['model_id','encode_p50_ms','search_p50_ms','batch_throughput_qps','batch_sequential_rank_mismatches']].style.format(precision=2))"""),
        md("""## Ошибки: длина и покрытие парсера

Покрытие относится к синтаксическому разбору выделенных формул в **запросе**. Оно не подтверждает понимание полной задачи или ограничений из прозы. Категории конструкций ниже являются пересекающимися лексическими прокси, а не экспертной математической классификацией."""),
        code("""for filename in ('final_by_length.png', 'final_by_parser_status.png', 'final_by_construction.png'):
    display(Image(filename=str(root / 'reports/figures' / filename)))
display(groups.loc[groups.dimension.eq('construction_proxy')].sort_values(['group','system']).style.format({'recall@10':'{:.4f}','mrr@10':'{:.4f}'}))"""),
        md("""## Реальные примеры дополнения и ухудшения

Примеры выбраны детерминированно по первым двум query ID в каждой диагностической группе. «Неверный top-1» означает отсутствие этого документа в опубликованных qrels, а не доказательство его математической неэквивалентности."""),
        code("""display(near_miss[['system','same_family_near_miss_top1','same_family_near_miss_top10','other_known_equivalent_top1','hard_misses_with_near_miss_top10']])
display(Image(filename=str(root / 'reports/figures/final_near_misses.png')))
display(ranking_differences)"""),
        code("""cols = ['category','query_id','query_text','hard_gold_text','math_bm25_notation_hard_rank','e5_c_hard_rank','symbolic_hard_rank','rrf_all_hard_rank','full_hybrid_hard_rank']
display(examples[cols].style.set_properties(**{'max-width':'420px','white-space':'pre-wrap'}))"""),
        md("""## Интерпретация и воспроизведение

Подробные выводы по H1–H5, ограничения сравнения со статьёй MathNet и причины ошибок приведены в `reports/final_report.md`, `reports/hypotheses_summary.md` и `reports/error_analysis.md`. Для повторного запуска используйте замороженную конфигурацию, скрипт ранжирования и затем отдельный скрипт анализа. Проверка манифеста отклонит изменённые данные, модели или код."""),
        code("""assert (root / 'reports/final_metrics_manifest.json').exists()
assert len(examples) <= 14
display(Markdown((root / 'reports/hypotheses_summary.md').read_text(encoding='utf-8')))"""),
    ]
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
    )
    client = NotebookClient(
        notebook,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    notebook = client.execute()
    nbformat.write(notebook, OUTPUT)
    manifest_path = ROOT / "reports/final_reporting_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["notebook_sha256"] = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
