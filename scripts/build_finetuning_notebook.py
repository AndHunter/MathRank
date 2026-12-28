"""Build a sequential Stage 7 notebook from frozen experiment artifacts."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(value):
    cells.append(nbf.v4.new_markdown_cell(value))


def code(value):
    cells.append(nbf.v4.new_code_cell(value))


md("""# MathRank · этап 7: Contrastive Learning для E5

Здесь анализируются три реальные обученные версии multilingual-e5-small и замороженный контроль. Обучение использует только программно проверенные контролируемые задачи. Два прежних dev-набора служат для сравнения конфигураций; новый holdout из 80 групп показан после выбора чекпоинтов и правила выбора модели. Официальный MathNet-Retrieve не использовался.""")
code("""from pathlib import Path
import hashlib, json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
ROOT=Path.cwd().resolve()
if not (ROOT/'configs/training.yaml').exists(): ROOT=ROOT.parent
manifest=json.loads((ROOT/'reports/finetuning_manifest.json').read_text(encoding='utf-8'))
for name,expected in manifest['outputs'].items():
    actual=hashlib.sha256((ROOT/'reports'/name).read_bytes()).hexdigest()
    assert actual==expected,name
print('Проверено',len(manifest['outputs']),'артефактов и выбран',manifest['selected_encoder'])""")

md("""## Данные и защита от утечки

A, B и C используют одинаковые якоря, положительные документы, 896 train-групп и 104 внутренние validation-группы. У каждой группы два проверенных отрицательных документа. В знаменатель InfoNCE не добавлялись другие документы батча. Holdout и непроверенная очередь реальных MathNet-пар исключены из обучения.""")
code("""audit=json.loads((ROOT/'reports/training_data_audit.json').read_text(encoding='utf-8'))
display(pd.DataFrame([audit['group_counts']]))
display(pd.DataFrame(audit['dataset_checksums']).T)
print('Пары из ручной очереди, исключённые из supervised:',audit['unverified_real_pairs_excluded'])
print('Пересечение исходных групп:',audit['pairwise_source_group_overlap'])
print('Новые holdout-шаблоны:',audit['templates']['holdout_templates'])
display(pd.DataFrame(audit['templates']['max_structural_overlap_by_template']['holdout']).T)""")

md("""## Smoke test и лог обучения

Forward, backward и обновление весов проверены на Intel Arc A380 перед тремя запусками. Использованы одинаковый seed, AdamW, 2e-5, температура 0.05, effective batch 16 и 56 обновлений. Чекпоинт выбран по внутренней validation loss. Loss разных конфигураций не является прямой метрикой качества: наборы negatives имеют разную сложность.""")
code("""smoke=json.loads((ROOT/'reports/smoke_training.json').read_text(encoding='utf-8'))
train=json.loads((ROOT/'reports/finetuning_train_manifest.json').read_text(encoding='utf-8'))
display(pd.DataFrame([smoke]))
display(pd.DataFrame(train['summaries'])[['dataset_id','best_step','best_validation_loss','total_updates','training_seconds_total_logged','peak_vram_mb']])
fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
for ax,name in zip(axes,['A_random','B_hard','C_mixed']):
    frame=pd.read_csv(ROOT/f'reports/training_runs/{name}_seed20261225.csv')
    ax.plot(frame.step,frame.train_loss,label='train')
    val=frame.dropna(subset=['validation_loss'])
    ax.plot(val.step,val.validation_loss,'o-',label='internal validation')
    ax.set_title(name);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
axes[0].set_ylabel('Local InfoNCE loss');axes[-1].legend();fig.tight_layout();plt.show()""")

md("""## Retrieval на одинаковых корпусах

Сравнение включает Hit@1, Recall@5/10/100, MRR@10, NDCG@10, margin и задержку. У каждого запроса один проверенный positive, поэтому Hit@K и Recall@K здесь численно совпадают. Holdout оценён только после фиксации трёх чекпоинтов.""")
code("""results=pd.read_csv(ROOT/'reports/finetuning_results.csv')
columns=['dataset_id','model_id','hit@1','recall@5','recall@10','recall@100',
         'mrr@10','ndcg@10','mean_margin','positive_above_negative_rate','latency_p95_ms']
display(results[columns].round(3))
fig,axes=plt.subplots(1,2,figsize=(13,4))
for ax,metric in zip(axes,['mrr@10','positive_above_negative_rate']):
    results.pivot(index='model_id',columns='dataset_id',values=metric).plot.bar(ax=ax)
    ax.set_ylabel(metric);ax.grid(axis='y',alpha=.2)
fig.tight_layout();plt.show()""")

md("""## По математическим шаблонам

Средняя метрика может скрыть нулевые результаты отдельных типов. Ниже видно, какие классы выиграли от дообучения и какие остались нерешёнными. Текущий holdout — два новых выражения двух переменных, а не новый домен олимпиадных задач.""")
code("""by=pd.read_csv(ROOT/'reports/finetuning_by_template.csv')
for dataset in ['original_120','supplemental_80','holdout_80']:
    print(dataset)
    display(by[by.dataset_id==dataset].pivot(index='task_kind',columns='model_id',values='mrr@10').round(3))""")

md("""## Cosine similarities и парные интервалы

Margin измеряет positive относительно известных отрицательных документов своей группы; retrieval ранжирует против всего корпуса. Поэтому положительный margin не гарантирует высокий Recall@K. Парный bootstrap даёт 95% интервалы для различий MRR@10 по запросам, но не учитывает вариацию обучения между seeds.""")
code("""pairs=pd.read_csv(ROOT/'reports/finetuning_pair_scores.csv')
bootstrap=pd.read_csv(ROOT/'reports/finetuning_bootstrap.csv')
display(bootstrap.round(3))
fig,axes=plt.subplots(1,3,figsize=(15,4))
for ax,dataset in zip(axes,['original_120','supplemental_80','holdout_80']):
    subset=pairs[pairs.dataset_id==dataset]
    for model in ['frozen_e5','A_random','B_hard','C_mixed']:
        ax.hist(subset[subset.model_id==model].margin,bins=30,alpha=.35,density=True,label=model)
    ax.axvline(0,color='black',linewidth=.8);ax.set_title(dataset);ax.set_xlabel('Positive − negative cosine')
axes[-1].legend(fontsize=7);fig.tight_layout();plt.show()""")

md("""## Выбор модели и интерпретация

Правило выбора было зафиксировано до просмотра holdout: максимальный невзвешенный средний MRR@10 на двух прежних dev-наборах. Если на holdout выигрывает другая модель, выбор не меняется задним числом. Ошибки и ограничения описаны в `reports/training_report.md`.""")
code("""choice=json.loads((ROOT/'reports/selected_encoder.json').read_text(encoding='utf-8'))
display(pd.DataFrame([choice['scores']]).T.rename(columns={0:'mean dev MRR@10'}).sort_values('mean dev MRR@10',ascending=False))
print('Выбран:',choice['model_id'],'; holdout использован для выбора:',choice['holdout_used_for_selection'])
assert choice['holdout_used_for_selection'] is False""")

md("""## Ограничения

Проведён один seed и одна эпоха. На исходных dev-наборах некоторые шаблоны остаются с MRR@10 = 0, а распределения positive и negative similarities не разделяются равномерно. Обучающие 1 000 групп представляют только восемь параметризованных бивариатных шаблонов. Нельзя переносить этот результат на произвольные олимпиадные задачи без экспертной разметки и новых независимых типов задач.""")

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
path = ROOT / "notebooks/06_encoder_finetuning.ipynb"
nbf.write(notebook, path)
print(path)
