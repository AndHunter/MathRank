"""Build the sequential, reproducible EDA notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "notebooks/01_eda.ipynb"

cells = [
    nbf.v4.new_markdown_cell("""# MathRank · этап 2: EDA и контроль утечки

Этот ноутбук последовательно запускает подготовку и описательный анализ закреплённых локальных данных. Он не обучает retrieval-модели и не оценивает их на официальном тесте. Для запуска нужны файлы `data/raw/` из этапа 1 и зависимости `python -m pip install -e \".[test]\"`. Изображения и численные результаты пересчитываются из Parquet; исходные qrels не меняются."""),
    nbf.v4.new_code_cell("""from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
import pyarrow.parquet as pq
from IPython.display import Image, Markdown, display

ROOT = Path.cwd() if (Path.cwd() / 'configs/data.yaml').exists() else Path.cwd().parent
assert (ROOT / 'data/manifest.json').exists(), 'Run from the project directory with stage-1 data.'

def run_script(name):
    result = subprocess.run([sys.executable, str(ROOT / 'scripts' / name)],
                            cwd=ROOT, capture_output=True, text=True, encoding='utf-8', check=True)
    print(name, 'completed; last output lines:')
    print('\\n'.join(result.stdout.splitlines()[-6:]))

run_script('prepare_data.py')
run_script('eda.py')
stats = json.loads((ROOT / 'reports/eda_stats.json').read_text(encoding='utf-8'))
leak = json.loads((ROOT / 'reports/leakage_stats.json').read_text(encoding='utf-8'))

def show_figure(name):
    display(Image(filename=str(ROOT / 'reports/figures' / name)))
"""),
    nbf.v4.new_markdown_cell("""## 1. Источники и время

Страна и соревнование берутся из опубликованных полей. Год извлекается только из четырёхзначного значения в названии соревнования; это неполное покрытие, поэтому временной график не отражает весь MathNet. Темы многометочные: задача может входить в несколько направлений."""),
    nbf.v4.new_code_cell("""m = stats['mathnet']
display(Markdown(f\"Самая частая страна — **{next(iter(m['country_top']))}** "
                 f\"({next(iter(m['country_top'].values())):,} задач). "
                 f\"Год известен по названию для **{m['year_coverage']:,}/{m['rows']:,}** "
                 f\"({m['year_coverage']/m['rows']:.1%}).\"))
show_figure('01_sources.png')
show_figure('02_year_topics.png')"""),
    nbf.v4.new_markdown_cell("""## 2. Языки и неполнота метаданных

Null в `language` сохраняется как отсутствие метки. Его нельзя интерпретировать как английский язык или использовать для проверки переводов без ручной валидации."""),
    nbf.v4.new_code_cell("""display(Markdown(f\"Языковая метка отсутствует у **{m['missing']['language null']:,}** задач "
                 f\"({m['language_missing_rate']:.1%}).\"))
show_figure('03_languages.png')
display(pd.DataFrame(list(m['missing'].items()), columns=['Field/status', 'Rows']))"""),
    nbf.v4.new_markdown_cell("""## 3. Длины условий, решений, формулы и изображения

Длины считаются по очищенному Markdown, оригинал хранится отдельно. Формулы извлекаются только из `$...$`, `$$...$$`, `\\(...\\)` и `\\[...\\]`; значения без явных разделителей не учитываются. При очистке отношения, ограничения и исходный LaTeX сохраняются."""),
    nbf.v4.new_code_cell("""display(Markdown(f\"Медиана условия **{m['problem_char_quantiles']['p50']:g}** символов, "
                 f\"решения **{m['solution_char_quantiles']['p50']:g}**. "
                 f\"Формулы найдены в **{m['rows_with_formulas']:,}** задачах; "
                 f\"изображения — в **{m['rows_with_images']:,}**.\"))
show_figure('04_core_lengths.png')
show_figure('05_math_images.png')"""),
    nbf.v4.new_markdown_cell("""## 4. Повторы и возможные переводы

Точное совпадение сравнивает исходный текст. Нормализованное сравнение сводит пробелы, Unicode NFC и базовую разметку Markdown. Близкие пары найдены через индекс редких токенов, а кандидаты на переводы — дополнительно через редкие длинные формулы. Такие пары не объявляются математически эквивалентными без эксперта."""),
    nbf.v4.new_code_cell("""display(Markdown(f\"Точных повторных строк: **{m['exact_duplicate_rows']:,}**; "
                 f\"после нормализации: **{m['normalized_duplicate_rows']:,}**. "
                 f\"Пары с разными явно указанными языками и близким текстом/формулой: "
                 f\"**{m['cross_language_duplicate_candidates']:,}**.\"))
show_figure('06_quality.png')"""),
    nbf.v4.new_markdown_cell("""## 5. Корпус Retrieve и семейства

Анализируются все 117 088 документов корпуса и 15 000 запросов. Суффиксы ID обозначают эквиваленты, near misses и оригиналы. Семейства без запроса тоже участвуют в проверке утечки."""),
    nbf.v4.new_code_cell("""r = stats['retrieve']
display(Markdown(f\"Всего **{r['all_families']:,}** семейств; "
                 f\"**{r['all_families']-r['query_families']:,}** без запроса. "
                 f\"Медианы длины: запрос **{r['query_char_quantiles']['p50']:g}**, "
                 f\"документ **{r['corpus_char_quantiles']['p50']:g}** символов.\"))
show_figure('07_retrieve_lengths.png')
show_figure('08_families.png')
display(pd.DataFrame(sorted(r['near_miss_distribution'].items()),
                     columns=['Near misses per query family', 'Families']))"""),
    nbf.v4.new_markdown_cell("""## 6. Easy, medium, hard

Сравнение проводится на тех же 15 000 запросах. Jaccard измеряет пересечение уникальных токенов запроса и его gold-варианта; точное совпадение формулы требует одинаковой записи после удаления пробелов. Это описательные признаки сложности, а не качество поисковой модели."""),
    nbf.v4.new_code_cell("""display(pd.DataFrame(r['tier_gold_features']).T)
show_figure('09_tier_differences.png')
display(Markdown('Медианный лексический Jaccard падает от easy к hard; '
                 'hard-варианты также заметно длиннее. Метки эквивалентности здесь не перепроверяются.'))"""),
    nbf.v4.new_markdown_cell("""## 7. Исключения и независимый пул

Совпадения проверены со всеми семействами Retrieve. Прямые причины в отчёте имеют заданный приоритет, а связанные задачи исключаются всей группой. Train/dev разбиты по группам до будущей генерации вариантов. Алгоритм не делает полного попарного сравнения корпусов; скрытые переводы без общей формулы остаются риском."""),
    nbf.v4.new_code_cell("""splits = leak['splits']
display(Markdown(f\"Исключено **{splits['counts']['excluded']:,}** задач: "
                 f\"**{splits['exclusion']['direct']:,}** напрямую и "
                 f\"**{splits['exclusion']['group_closure']:,}** по группе. "
                 f\"Независимый пул **{splits['counts']['train']+splits['counts']['dev']:,}**: "
                 f\"train **{splits['counts']['train']:,}**, "
                 f\"dev **{splits['counts']['dev']:,}**.\"))
show_figure('10_leakage_splits.png')
assert splits['group_overlap'] == 0
display(pd.DataFrame(list(leak['direct_primary_reason_counts'].items()),
                     columns=['Primary reason', 'Rows']))"""),
    nbf.v4.new_markdown_cell("""## 8. Пилотный dev-бенчмарк и проверки

Контролируемые алгебраические задачи помечены `symbolically_verified`: SymPy подтвердил, что в алгебраическом корпусе каждому запросу эквивалентен только его положительный документ. Для автоматических метрик нужно ограничить корпус `source_type=controlled_algebra`. Это **не** экспертная разметка олимпиадных пар. Олимпиадные задачи из независимого dev помечены `manual_pending`; их пары и отрицательные документы перечислены в `reports/manual_review.csv` и исключены из автоматического подсчёта метрик до ручной проверки."""),
    nbf.v4.new_code_cell("""pilot_root = ROOT / 'data/processed/pilot'
verified = pq.read_table(pilot_root / 'verified_qrels.parquet').to_pandas()
pending = pq.read_table(pilot_root / 'pending_qrels.parquet').to_pandas()
assert verified.query_id.is_unique and pending.query_id.is_unique
assert set(verified.query_id).isdisjoint(set(pending.query_id))
assert (verified.verification_status == 'symbolically_verified').all()
assert (pending.verification_status == 'manual_pending').all()
display(Markdown(f\"Проверенных алгебраических запросов: **{len(verified)}**; "
                 f\"олимпиадных запросов на ручную проверку: **{len(pending)}**.\"))
display(Markdown('К этапу 3 можно переходить после проверки спорных кандидатов на перевод '
                 'и ручной разметки олимпиадной части dev; официальный тест остаётся закрытым '
                 'для промежуточного выбора моделей.'))"""),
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
