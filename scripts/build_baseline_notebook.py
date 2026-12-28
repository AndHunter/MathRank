"""Build the sequential classical-baseline notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "notebooks/02_classical_baselines.ipynb"

cells = [
    nbf.v4.new_markdown_cell("""# MathRank · этап 3: Classical Information Retrieval

Ноутбук пересчитывает десять заранее зафиксированных конфигураций четырёх sparse-моделей **только** на программно проверенном синтетическом dev-наборе (120 запросов, 360 документов). Олимпиадные пары `manual_pending` и официальный MathNet-Retrieve не участвуют. Все документы передаются моделям лишь как `(opaque_doc_id, text)`; семейства и qrels используются только после поиска для оценки."""),
    nbf.v4.new_code_cell("""from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
import pyarrow.parquet as pq
from IPython.display import Image, Markdown, display

ROOT = Path.cwd() if (Path.cwd() / 'configs/baselines.yaml').exists() else Path.cwd().parent
result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_baselines.py')],
                        cwd=ROOT, capture_output=True, text=True, encoding='utf-8', check=True)
print(result.stdout)
summary = pd.read_csv(ROOT / 'reports/baseline_results.csv')
per_query = pd.read_csv(ROOT / 'reports/baseline_per_query.csv')
manifest = json.loads((ROOT / 'reports/baseline_manifest.json').read_text(encoding='utf-8'))
assert len(summary) == 10 and len(per_query) == 1200
def show_figure(name):
    display(Image(filename=str(ROOT / 'reports/figures' / name)))
"""),
    nbf.v4.new_markdown_cell("""## 1. Качество на едином корпусе

Hit@K показывает, найден ли хотя бы один положительный документ; Recall@K делит число найденных положительных на их общее число. Здесь на запрос ровно один положительный, поэтому они численно равны. MRR@10 и NDCG@10 учитывают позицию. Порядок при одинаковых scores задаётся непрозрачным ID документа, а дубликаты выдачи учитываются один раз."""),
    nbf.v4.new_code_cell("""display(summary[['model_id','hit@1','recall@5','recall@10','recall@100','mrr@10','ndcg@10']].round(3))
show_figure('11_baseline_quality.png')
best = summary.sort_values('recall@10', ascending=False).iloc[0]
display(Markdown(f\"Максимальный Recall@10 на этом dev: **{best.model_id}** ({best['recall@10']:.3f}). \"
                 'Это результат на контролируемых алгебраических шаблонах, а не на олимпиадных задачах.'))"""),
    nbf.v4.new_markdown_cell("""## 2. Предзаданные сравнения

Word TF-IDF сравнивает униграммы и диапазон 1–2; char TF-IDF — диапазоны 3–5 и 2–6. Три BM25-ветви меняют по одному параметру `k1` или `b`. Math-aware BM25 сравнивает исходную токенизацию, нормализацию математических обозначений и дополнительно канонизацию переменных. Все варианты объявлены в `configs/baselines.yaml` до запуска; выбор по официальному тесту не проводился."""),
    nbf.v4.new_code_cell("""display(summary[['model_id','parameters','hit@1','recall@10']].round(3))
base = summary.set_index('model_id')
display(Markdown(f\"Math-aware notation vs word BM25: разница Recall@10 "
                 f\"{base.loc['math_bm25_notation','recall@10']-base.loc['bm25_default','recall@10']:+.3f}; "
                 f\"канонизация переменных поверх notation: "
                 f\"{base.loc['math_bm25_variables','recall@10']-base.loc['math_bm25_notation','recall@10']:+.3f}.\"))"""),
    nbf.v4.new_markdown_cell("""## 3. Стоимость поиска

Индекс строится один раз. Latency включает обработку одного запроса и поиск top-100 после пяти прогревочных запросов; измерения P50/P95 получены в отдельных процессах. RSS включает интерпретатор Python и загруженный dev-набор, поэтому это наблюдаемый объём процесса, а не чистый размер модели."""),
    nbf.v4.new_code_cell("""display(summary[['model_id','latency_p50_ms','latency_p95_ms','build_seconds',
                 'index_bytes','observed_peak_rss_mb']].round(2))
show_figure('12_baseline_cost.png')"""),
    nbf.v4.new_markdown_cell("""## 4. Ошибки по типам математических задач

Положительные варианты используют другую переменную и/или форму условия. Hard negatives похожи на запрос, но меняют коэффициент, знак отношения или область определения. Диаграмма показывает, где модели выбирают такую лексическую ловушку вместо эквивалента."""),
    nbf.v4.new_code_cell("""display(per_query.groupby(['model_id','task_kind'])['hit@1'].mean().unstack().round(2))
show_figure('13_baseline_by_task.png')"""),
    nbf.v4.new_markdown_cell("""## 5. Проверенные примеры выдачи

Ниже выводятся реальные строки этого запуска. `role` присоединяется только после ранжирования для анализа; модель его не видит."""),
    nbf.v4.new_code_cell("""queries = {r['query_id']:r for r in pq.read_table(ROOT/'data/processed/baseline_dev/queries.parquet').to_pylist()}
docs = {r['doc_id']:r for r in pq.read_table(ROOT/'data/processed/baseline_dev/corpus.parquet').to_pylist()}
gold = {r['query_id']:r['doc_id'] for r in pq.read_table(ROOT/'data/processed/baseline_dev/qrels.parquet').to_pylist()}
predictions = [json.loads(line) for line in (ROOT/'reports/baseline_predictions.jsonl').open(encoding='utf-8')]
for wanted_role in ('positive','hard_negative'):
    found = next((p for p in predictions if p['model_id']=='math_bm25_variables'
                  and p['hits'] and docs[p['hits'][0]['doc_id']]['role']==wanted_role), None)
    if found:
        qid = found['query_id']; top = docs[found['hits'][0]['doc_id']]
        display(Markdown(f\"**{wanted_role}** — {queries[qid]['task_kind']}  \\n"
                         f\"Запрос: {queries[qid]['text']}  \\n"
                         f\"Top-1: {top['text']}  \\n"
                         f\"Gold: {docs[gold[qid]]['text']}\"))"""),
    nbf.v4.new_markdown_cell("""## 6. Интерпретация H1

По синтетическому dev-набору можно сравнить реализацию BM25 с математической токенизацией и без неё. **Подтвердить H1 пока нельзя:** исходный критерий требует независимой итоговой оценки на официальном `hard` после фиксации конфигураций и достаточных данных для доверительного интервала. Этот этап не использует официальный тест и не делает вывода об олимпиадной эквивалентности."""),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    },
)
path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, path)
print(path)
