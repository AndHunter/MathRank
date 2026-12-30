# Символьная проверка: 600 сохранённых пар

Источник: `reports/symbolic_equivalence_pairs.csv` (без новой генерации). Положительная метка определяется `role=positive`; оба negative-роли составляют отрицательные 400 пар.

Версия проверки: v1.0.1, commit `ad18d18e606dc7fe269f344d3e1ad7022bfdb823`; [запуск и запись пар](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/scripts/run_symbolic_experiments.py), [трёхзначное отношение](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/features/equivalence.py).

Матрица 2×3: `symbolic_confusion.csv`. TP=200, TN=380, FP=0, FN=0, Unknown positive=0, Unknown negative=20. Conditional precision на решённых парах=1.000; conditional recall=1.000; recall с Unknown как непринятым положительным решением=1.000. Для 20 Unknown типы и причины перечислены в `symbolic_unknown_reasons.csv`. Unknown не является отрицательным доказательством; исходная причина `unsupported_or_unproved_class`.

Реальное покрытие парсера взято из `reports/symbolic_parse_coverage.csv` и `reports/real_mathnet_parser_report.md`; это анализ отдельных формул без проверенных меток эквивалентности реальных пар. В файле покрытия 800 строк; нельзя вычислять на нём precision.
