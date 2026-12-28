"""Create the executable stage-8 analysis notebook from saved run artifacts."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
notebook = nbf.v4.new_notebook()
notebook.metadata.kernelspec = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
notebook.cells = [
    nbf.v4.new_markdown_cell("""# MathRank · этап 8: Hybrid Retrieval и Learning to Rank

Этот ноутбук читает результаты воспроизводимого запуска `build_ranking_dataset.py` →
`train_ranker.py` → `run_hybrid_experiments.py`. Официальный MathNet-Retrieve здесь не используется.
Обучение ранжировщика выполнялось только на новых проверенных группах, не входивших в обучение E5-C.
Все методы reranking получают один сохранённый пул кандидатов на запрос; qrels остаются вне признаков."""),
    nbf.v4.new_code_cell("""from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
reports = ROOT / 'reports'
data = ROOT / 'data/processed/ranking'
train_manifest = json.loads((reports/'ranking_train_manifest.json').read_text(encoding='utf-8'))
hybrid_manifest = json.loads((reports/'hybrid_manifest.json').read_text(encoding='utf-8'))
results = pd.read_csv(reports/'hybrid_results.csv')
per_query = pd.read_csv(reports/'hybrid_per_query.csv')
coverage = pd.read_csv(reports/'hybrid_coverage.csv')
bootstrap = pd.read_csv(reports/'hybrid_bootstrap.csv')
assert set(results.dataset_id) == {'original_120', 'supplemental_80'}
assert set(per_query.query_id).isdisjoint(set(train_manifest['train_query_ids']))
display(Markdown(f\"**Обучение:** {len(train_manifest['train_query_ids'])} групп; "
                 f\"внутренняя validation: {len(train_manifest['validation_query_ids'])}; "
                 f\"выбранная функция потерь: `{train_manifest['selected_loss']}`.\"))"""),
    nbf.v4.new_markdown_cell("""## Покрытие кандидатов

Oracle Recall измеряет только наличие релевантного документа в пуле. Его не следует
смешивать с качеством сортировки. При K=20/50/100 сравниваются отдельные retriever и их union;
после ограничения бюджета используется сохранённый фиксированный пул."""),
    nbf.v4.new_code_cell("""table = coverage.groupby(['dataset_id','source','source_k']).agg(
    oracle_recall=('oracle_recall','mean'), mean_pool=('pool_size','mean')).reset_index()
display(table.pivot_table(index=['dataset_id','source'], columns='source_k', values='oracle_recall').round(3))
display(Image(filename=str(reports/'figures/63_candidate_coverage.png')))"""),
    nbf.v4.new_markdown_cell("""## Качество и скорость

Сравнение на двух заранее зафиксированных dev-наборах. В каждом есть один программно
проверенный gold на запрос. Значения не показывают качество на реальных олимпиадных задачах."""),
    nbf.v4.new_code_cell("""focus = ['math_bm25','e5_c','symbolic','rrf_all','ranker_text',
         'ranker_all_retrieval','ranker_math','full_hybrid']
display(results[results.system.isin(focus)][['dataset_id','system','hit@1','recall@5',
    'recall@10','recall@100','mrr@10','ndcg@10','latency_p95_ms']].round(3))
display(Image(filename=str(reports/'figures/61_hybrid_quality.png')))
display(Image(filename=str(reports/'figures/62_hybrid_latency.png')))"""),
    nbf.v4.new_markdown_cell("""## Абляция и гипотезы H3/H4

`ranker_all_retrieval` и `ranker_math` обучены на одинаковых группах и сравниваются на
одинаковых сохранённых кандидатах. Первый использует все retrieval scores, включая Symbolic;
второй добавляет парные признаки структуры. `ranker_text` показывает вклад Symbolic и AST
относительно текстовых и sparse/dense сигналов. Доверительные интервалы относятся только к
вариации запросов, при одном seed обучения."""),
    nbf.v4.new_code_cell("""display(pd.DataFrame(train_manifest['models'])[['loss','variant','validation_mrr@10',
    'best_iteration','fit_groups']].round(3))
display(bootstrap.round(3))
display(Image(filename=str(reports/'figures/64_ranker_features.png')))"""),
    nbf.v4.new_markdown_cell("""## Поддержка парсера и ошибки

Разделение показывает, где ограниченный символьный парсер смог построить точную сигнатуру.
В этих контролируемых наборах Symbolic Retrieval имеет потолок 100%; выводы о более широких
классах задач невозможны. Ниже показаны реальные тексты запросов и документов из dev."""),
    nbf.v4.new_code_cell("""support = pd.read_csv(reports/'hybrid_by_support.csv')
display(support[support.system.isin(focus)].round(3))
examples = json.loads((reports/'hybrid_examples.json').read_text(encoding='utf-8'))
for example in examples[:3]:
    display(Markdown(f\"**{example['dataset_id']}** · `{example['query_id']}`  \\\n+Query: {example['query']}  \\\n+Gold: {example['gold'][0]}  \\\n+Math BM25 top: {example['bm25_top'][0]}  \\\n+Full hybrid top: {example['full_top'][0]}\"))"""),
    nbf.v4.new_markdown_cell("""## Вывод

Объединённый пул покрывает gold в контролируемых dev, но CatBoost с AST-признаками
переобучается на синтетический класс обучения. H3 и H4 на этом этапе не подтверждены.
Следующий шаг требует независимой экспертной разметки реальных задач и более разнообразных
проверенных групп; официальный тест остаётся закрытым до этапа 9."""),
]
target = ROOT / "notebooks/07_hybrid_ranking.ipynb"
target.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, target)
print(target)
