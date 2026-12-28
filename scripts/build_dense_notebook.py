"""Build the sequential stage-4 analysis notebook."""

from pathlib import Path

import nbformat as nbf

root = Path(__file__).resolve().parents[1]
path = root / "notebooks/03_dense_retrieval.ipynb"

cells = [
    nbf.v4.new_markdown_cell("""# MathRank · этап 4: Dense Retrieval

Ноутбук анализирует сохранённый локальный прогон. Для запуска с нуля первая ячейка вызывает `scripts/run_dense_baselines.py`. Два набора имеют программно проверенные qrels: исходные 120 задач этапа 3 и 80 новых задач четырёх других шаблонов. Непроверенные реальные документы присутствуют только в дополнительном корпусе без расчёта метрик. Официальный MathNet-Retrieve не используется."""),
    nbf.v4.new_code_cell("""from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd() if (Path.cwd() / 'configs/dense.yaml').exists() else Path.cwd().parent
if not (ROOT / 'reports/dense_results.csv').exists():
    subprocess.run([sys.executable, str(ROOT / 'scripts/run_dense_baselines.py')], cwd=ROOT, check=True)
subprocess.run([sys.executable, str(ROOT / 'scripts/summarize_dense.py')], cwd=ROOT, check=True)
results = pd.read_csv(ROOT / 'reports/dense_results.csv')
per = pd.read_csv(ROOT / 'reports/dense_per_query.csv')
manifest = json.loads((ROOT / 'reports/dense_manifest.json').read_text(encoding='utf-8'))
assert set(results.dataset_id) == {'original_120', 'supplemental_80'}
assert set(per.dataset_id) == {'original_120', 'supplemental_80'}

def show(name):
    display(Image(filename=str(ROOT / 'reports/figures' / name)))
"""),
    nbf.v4.new_markdown_cell("""## 1. Проверка классического top-K

Нулевые и отрицательные scores теперь входят в полный top-K; ничьи сортируются по непрозрачному ID. Исходные результаты сохранены в `reports/stage3_original/`; влияние исправления на Recall@100 приведено ниже."""),
    nbf.v4.new_code_cell(
        """display(Markdown((ROOT / 'reports/stage3_score_audit.md').read_text(encoding='utf-8')))"""
    ),
    nbf.v4.new_markdown_cell("""## 2. Сравнение качества

Внутри каждого набора все методы видят одинаковые запросы и корпус. При одном gold на запрос Hit@K и Recall@K численно равны; общее определение метрик сохраняется для нескольких релевантных документов."""),
    nbf.v4.new_code_cell("""display(results[['dataset_id','model_id','hit@1','recall@5','recall@10','recall@100','mrr@10','ndcg@10']].round(3))
show('21_dense_quality.png')"""),
    nbf.v4.new_markdown_cell("""## 3. Стоимость и проверка индекса

Полное время запроса разделено на кодирование и точный поиск FAISS IndexFlatIP. Размер индекса исключает веса энкодера; `cache_hit` показывает повторное использование векторов. Пик VRAM означает память, выделенную PyTorch."""),
    nbf.v4.new_code_cell("""display(results[['dataset_id','model_id','cache_hit','latency_p95_ms','encode_p95_ms','vector_search_p95_ms','document_encode_seconds','index_build_seconds','index_bytes','peak_ram_mb','peak_vram_mb','faiss_numpy_rank_mismatches']].round(2))
show('22_dense_latency.png')"""),
    nbf.v4.new_markdown_cell("""## 4. Эквивалентные пары и near misses

Гистограммы сравнивают cosine similarity положительного документа, лексически близкого hard negative и случайного документа того же семейства. Высокое сходство near miss показывает ошибки в учёте коэффициентов, операций и ограничений."""),
    nbf.v4.new_code_cell("""dense = per[per.model_id.isin(['e5_raw','bge_m3_raw','qwen3_raw'])]
display(dense.groupby(['dataset_id','model_id']).apply(
    lambda x: pd.Series({'near_miss_ge_positive': (x.cosine_hard_negative >= x.cosine_positive).mean(),
                         'median_positive_minus_near_miss': (x.cosine_positive - x.cosine_hard_negative).median()}),
    include_groups=False).round(3))
show('23_dense_cosine.png')"""),
    nbf.v4.new_markdown_cell("""## 5. Разбор ошибок

Тепловая карта показывает Recall@10 по восьми математическим шаблонам. Длина условия связана с типом задачи, поэтому её график описательный. Положительные пары меняют обозначения или форму условия; hard negatives меняют математический смысл."""),
    nbf.v4.new_code_cell("""display(per.pivot_table(index=['dataset_id','model_id'], columns='task_kind', values='recall@10', aggfunc='mean').round(2))
show('24_dense_by_task.png')
show('25_dense_length.png')"""),
    nbf.v4.new_markdown_cell("""## 6. Воспроизводимость и вывод

Манифест фиксирует ревизии, зависимости и SHA-256 результатов. FAISS сопоставлен с точным NumPy-поиском. Корпус из 800 документов включает 200 реальных задач независимого MathNet dev без полной разметки: его метрики не рассчитывались. Выбор кандидата для будущего дообучения объяснён в отчёте; обучение на этом этапе не проводится."""),
    nbf.v4.new_code_cell("""display(pd.DataFrame(manifest['models']))
display(Markdown((ROOT / 'reports/dense_report.md').read_text(encoding='utf-8').split('## Выбор кандидата и ограничения')[-1]))"""),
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
