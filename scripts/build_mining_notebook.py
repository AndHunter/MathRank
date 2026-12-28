"""Build the sequential Stage 6 dataset inspection notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(value):
    cells.append(nbf.v4.new_markdown_cell(value))


def code(value):
    cells.append(nbf.v4.new_code_cell(value))


md("""# MathRank · этап 6: hard negatives и обучающие данные

Этот ноутбук читает результаты `scripts/build_training_dataset.py`. Основной supervised-набор содержит только контролируемые алгебраические задачи с программно проверенными метками. Исходные олимпиадные тексты используются как независимые train-источники и как корпус для очереди ручной проверки, но не получают автоматическую разметку. Официальный MathNet-Retrieve и существующие dev-семейства в построении не участвуют.""")
code("""from pathlib import Path
import hashlib, json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
ROOT = Path.cwd().resolve()
if not (ROOT / 'configs/mining.yaml').exists(): ROOT = ROOT.parent
base = ROOT / 'data/processed/training'
manifest = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))
for item in manifest['files']:
    path = base / item['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], item['path']
print('Проверено файлов:', len(manifest['files']))""")

md("""## Размеры и экспериментальный дизайн

A, B и C используют одинаковые запросы и положительные пары; в каждой группе два отрицательных примера. Это позволяет в дальнейшем сопоставить влияние hard-negative обучения при равном числе примеров. Метаданные аудита нельзя подавать энкодеру как входные признаки.""")
code("""groups = pd.read_parquet(base / 'groups.parquet')
holdout = pd.read_parquet(base / 'holdout_groups.parquet')
pairs = pd.read_parquet(base / 'pairs.parquet')
triplets = pd.read_parquet(base / 'triplets.parquet')
display(pd.DataFrame({'artifact':['train groups','holdout groups','pairs','triplets'],
                      'rows':[len(groups),len(holdout),len(pairs),len(triplets)]}))
display(triplets.groupby(['dataset_id','negative_type']).size().unstack(fill_value=0))
assert triplets.groupby('dataset_id').group_id.nunique().eq(len(groups)).all()
assert triplets.groupby(['dataset_id','group_id']).size().eq(2).all()""")

md("""## Происхождение меток

Положительные варианты получены из точных тождеств двух переменных и переименования обозначений. Easy и medium выбираются из других доказуемо неэквивалентных групп; hard создаются изменением выражения или добываются retrieval-методами, после чего их метка проверяется отдельно. `Unknown` не переносится в supervised-файлы.""")
code("""display(pairs.groupby(['verification_method','label','negative_type']).size().rename('rows').reset_index())
display(pairs.groupby(['template_family','negative_type']).size().unstack(fill_value=0))
sample = pairs[pairs.group_id == pairs.group_id.iloc[0]]
display(sample[['role','query','document','label','transformation_type','e5_cosine']])
assert set(pairs.verification_method) == {'symbolic_exact'}""")

md("""## Сложность для frozen E5

Cosine similarity измерен закреплённой моделью E5 без дообучения. Для каждого запроса сравнивается score положительного документа с отрицательными. Высокое сходство negative не делает его релевантным; метка задаётся символьной проверкой. Близость по длине и формату также проверяется, чтобы уменьшить побочные признаки.""")
code("""fig, axes = plt.subplots(1,2,figsize=(12,4))
for role, frame in pairs.groupby('negative_type'):
    axes[0].hist(frame.e5_cosine,bins=35,alpha=.4,density=True,label=role or 'positive')
axes[0].legend(); axes[0].set_xlabel('E5 cosine')
pairs.assign(document_chars=pairs.document.str.len()).boxplot(column='document_chars',by='negative_type',ax=axes[1],rot=25)
axes[1].set_ylabel('Document characters')
plt.suptitle(''); fig.tight_layout(); plt.show()
positive = pairs[pairs.label == 1].set_index('group_id').e5_cosine
negatives = pairs[pairs.label == 0].copy()
negatives['above_positive'] = negatives.apply(lambda row: row.e5_cosine > positive[row.group_id],axis=1)
display(negatives.groupby('negative_type').above_positive.agg(['mean','sum','count']).round(3))""")

md("""## Четыре метода поиска

BM25, Math BM25, frozen E5 и Symbolic Retrieval искали кандидатов только в контролируемом train-корпусе. Для отдельной диагностической очереди те же методы индексировали 7 644 реальные train-задачи MathNet. Пары с ними не включены в обучение, поскольку проверка отдельной формулы не доказывает нерелевантность всей задачи.""")
code("""candidates = pd.read_parquet(base / 'mining_candidates.parquet')
queue = pd.read_parquet(base / 'manual_review_queue.parquet')
display(candidates.groupby('method').agg(candidates=('candidate_id','count'),queries=('group_id','nunique')))
display(queue.groupby('method').size().rename('pending').reset_index())
assert set(queue.review_status) == {'pending'}
print('Непроверенные реальные пары:',len(queue))""")

md("""## Независимость и остаточные риски

Аудит исключает source ID из прежнего dev, сравнивает точные математические сигнатуры и ищет близкие тексты через шинглы и сокращённый список кандидатов. Ключи для будущего in-batch маскирования лежат отдельно. Количество параметризаций не равно количеству независимых математических идей: train содержит восемь генераторных шаблонов, holdout — два новых.""")
code("""quality = json.loads((base/'dataset_quality.json').read_text(encoding='utf-8'))
display(pd.DataFrame([quality['pair_verification']]))
display(pd.DataFrame([quality['duplicate_audit']]).drop(columns=['near_example_indices','cross_split_example_indices']))
print('Train templates:',quality['train_templates'])
print('Holdout templates:',quality['holdout_templates'])
mask = pd.read_parquet(base/'batch_mask_keys.parquet')
assert mask.group_id.nunique() == len(groups)
assert not set(groups.source_task_id) & set(holdout.source_task_id)""")

md("""## Вывод

Набор A/B/C готов к пилотному сравнению режимов обучения E5 на контролируемых двухпеременных алгебраических задачах. Он не даёт оснований утверждать улучшение на реальных олимпиадных задачах: нужна ручная проверка отобранных пар и больше независимых математических типов. На этом этапе модель не обучается.""")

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
path = ROOT / "notebooks/05_hard_negative_mining.ipynb"
nbf.write(notebook, path)
print(path)
