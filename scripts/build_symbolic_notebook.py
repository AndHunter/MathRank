"""Build the sequential Stage 5 analysis notebook from verified artifacts."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# MathRank · этап 5: Mathematical Structure Engineering

В этом ноутбуке показаны результаты ограниченного символического парсера и поиска. Входы — **только** два независимых проверенных dev-набора с 120 и 80 запросами. Результаты E5/Qwen3 заимствованы из этапа 4 после проверки контрольных сумм; остальные методы пересчитаны скриптом `scripts/run_symbolic_experiments.py`. Официальный MathNet-Retrieve здесь не используется.""")
code("""from pathlib import Path
import hashlib, json, sys
ROOT = Path.cwd().resolve()
if not (ROOT / 'configs/symbolic.yaml').exists():
    ROOT = ROOT.parent
assert (ROOT / 'configs/symbolic.yaml').exists()
sys.path.insert(0, str(ROOT))
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from src.preprocessing.math_parser import parse_problem
from src.features.math_ast import extract_ast
from src.features.equivalence import check_equivalence

manifest = json.loads((ROOT / 'reports/symbolic_manifest.json').read_text(encoding='utf-8'))
for name, expected in manifest['outputs'].items():
    actual = hashlib.sha256((ROOT / 'reports' / name).read_bytes()).hexdigest()
    assert actual == expected, name
print('SHA-256 проверены:', len(manifest['outputs']), 'артефактов')""")

md("""## Структурное представление

Парсер принимает ограниченную грамматику, сохраняет исходную LaTeX-формулу, строит SymPy-дерево и возвращает `unsupported` вместо исполнения произвольного текста. Нормализация имён переменных сохраняет отношения, числа и ОДЗ. Проверка эквивалентности возвращает `Equivalent`, `Non-equivalent` или `Unknown`.""")
code("""a = parse_problem(r'Expand $(x+3)(x+4)$.')
b = parse_problem(r'Write $z^2+7z+12$.')
c = parse_problem(r'Expand $(x+3)(x+5)$.')
feature = extract_ast(a)
display(pd.DataFrame([{'raw': a.main_raw, 'status': a.status, 'nodes': feature.node_count,
                       'depth': feature.depth, 'operators': feature.operators,
                       'degree': feature.degree, 'monomials': feature.monomial_count}]))
print('Положительный вариант:', check_equivalence(a, b))
print('Hard negative:', check_equivalence(a, c))""")

md("""## Единое сравнение

Шесть моделей ранжируют один и тот же корпус в пределах каждого набора. При одном релевантном документе Hit@K и Recall@K численно равны, но семантически это разные метрики. Индексирование и запрос измерены отдельно; задержка плотных моделей взята из проверенного прогона этапа 4.""")
code("""results = pd.read_csv(ROOT / 'reports/symbolic_results.csv')
cols = ['dataset_id','model_id','hit@1','recall@5','recall@10','recall@100',
        'mrr@10','ndcg@10','latency_p50_ms','latency_p95_ms','build_seconds','provenance']
display(results[cols].round(3))
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, metric in zip(axes, ['recall@10', 'latency_p50_ms']):
    results.pivot(index='model_id', columns='dataset_id', values=metric).plot.bar(ax=ax)
    ax.set_ylabel(metric); ax.grid(axis='y', alpha=.2)
fig.tight_layout(); plt.show()""")

md("""## Ошибки по шаблонам

AST Similarity не доказывает тождество и часто выбирает лексически близкий hard negative. Символическая сигнатура объединяет раскрытые и факторизованные формы и сохраняет ограничения области определения. Таблица ниже показывает эффект отдельно для восьми контролируемых типов, без обобщения на произвольные олимпиадные задачи.""")
code("""per_query = pd.read_csv(ROOT / 'reports/symbolic_per_query.csv')
for dataset in ['original_120', 'supplemental_80']:
    print(dataset)
    display(per_query[per_query.dataset_id == dataset].pivot_table(
        index='task_kind', columns='model_id', values='recall@10', aggfunc='mean').round(3))
pairs = pd.read_csv(ROOT / 'reports/symbolic_equivalence_pairs.csv')
for dataset in ['original_120', 'supplemental_80']:
    sample = pairs[(pairs.dataset_id == dataset) & (pairs.role.isin(['positive','hard_negative']))]
    qid = sample.query_id.iloc[0]
    display(sample[sample.query_id == qid][['role','query_text','document_text','verdict']])""")

md("""## Покрытие и консервативность вердиктов

На контролируемых парах проверяется доля `Unknown` и ложных Equivalent. Это не оценка FPR для всей математики. Реальные MathNet-задачи используются только для анализа того, сколько формул разбирается; их непроверенные qrels не входят в retrieval-метрики.""")
code("""coverage = pd.read_csv(ROOT / 'reports/symbolic_parse_coverage.csv')
real = pd.read_csv(ROOT / 'reports/real_mathnet_parser_coverage.csv')
display(pairs.groupby(['dataset_id','role','verdict']).size().rename('pairs').reset_index())
display(coverage.groupby(['dataset_id','kind'])[['canonical']].agg(['mean','count']).round(3))
display(pd.DataFrame([manifest['real_coverage']]).drop(columns=['reasons']).round(3))
print('Основные причины отсутствия разбора:', manifest['real_coverage']['reasons'])""")

md("""## Контролируемые преобразования и ручная проверка

Список примеров и ожидаемых меток зафиксирован до оценки. Для известных классов метка обоснована точным полиномиальным тождеством, множеством решений или ОДЗ. `Unknown` не трактуется как отрицательная метка. Автоматические вердикты по олимпиадным парам добавлены в очередь как диагностика; все 20 записей остаются `pending`.""")
code("""robustness = pd.read_csv(ROOT / 'reports/symbolic_robustness.csv')
display(robustness[['transformation','expected','actual','correct','justification']])
assert robustness.correct.all()
manual = pd.read_csv(ROOT / 'reports/manual_review.csv')
print('Ручная проверка:', len(manual), 'записей;', manual.review_status.value_counts().to_dict())
assert set(manual.review_status) == {'pending'}""")

md("""## Интерпретация

На этих 200 специально контролируемых задачах доказуемая канонизация даёт идеальный top-1. Высокий результат обусловлен узким набором алгебраических классов и не подтверждает качество на произвольных олимпиадных задачах. На реальном dev-пуле многие формулы остаются вне грамматики, а успешный разбор одной формулы не означает понимания всей задачи. Для следующей стадии потребуется экспертная разметка более разнообразных пар.""")

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    },
)
path = ROOT / "notebooks/04_symbolic_retrieval.ipynb"
path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, path)
print(path)
