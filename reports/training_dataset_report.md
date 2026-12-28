# Этап 6: обучающий датасет

Сформировано 1000 контролируемых train-групп и 80 независимых holdout-групп новых шаблонов (`holdout_pairs.parquet`, 240 проверенных пар). Источники-seed взяты из 7 644 независимых train-задач MathNet, по одному исходному `group_id` на синтетическую группу. **Тексты олимпиадных задач не преобразованы и не получили автоматической метки.** Варианты созданы новым алгебраическим генератором.

Основной supervised-файл: 7000 пар — 1000 положительных и 6000 отрицательных. Доля программно проверенных supervised-меток — 100%; эвристических и непроверенных меток в нём нет. 152 непроверенных реальных пар вынесены в отдельную очередь (2.1% от всех предложенных пар).

## Сопоставимые наборы

| dataset_id   |   easy |   hard |
|:-------------|-------:|-------:|
| A_random     |   2000 |      0 |
| B_hard       |      0 |   2000 |
| C_mixed      |   1000 |   1000 |

Каждый набор содержит те же 1 000 исходных групп, те же положительные документы и ровно два negative на группу. A использует два случайных; B — изменённый математический объект и mined hard; C — один случайный и один mined hard. В файл triplets записаны ключи канонической сигнатуры для маскирования потенциальных false negatives при будущих in-batch шагах; энкодеру эти метаданные не передаются.

![Balance](figures/42_mining_balance.png)

## Разнообразие

| template_family    |     |   easy |   hard |   medium |
|:-------------------|----:|-------:|-------:|---------:|
| bilinear_product   | 125 |    250 |    375 |      125 |
| binomial_product   | 125 |    250 |    375 |      125 |
| common_factor      | 125 |    250 |    375 |      125 |
| difference_squares | 125 |    250 |    375 |      125 |
| distributed_linear | 125 |    250 |    375 |      125 |
| shifted_square     | 125 |    250 |    375 |      125 |
| square_difference  | 125 |    250 |    375 |      125 |
| square_sum         | 125 |    250 |    375 |      125 |

### Типы преобразований

| transformation_type                |   pairs |
|:-----------------------------------|--------:|
| different_template                 |    2000 |
| variable_rename_and_algebraic_form |    1000 |
| same_template_different_expression |    1000 |
| coefficient_or_operator_change     |    1000 |
| retrieval_mined_exactly_checked    |    1000 |
| sign_change                        |     750 |
| power_change                       |     125 |
| operator_change                    |     125 |

Уникальных исходных задач: 1000; исходных групп: 1000. Но математически здесь только 8 train-шаблонов; 1 000 параметризаций нельзя считать 1 000 независимыми типами задач. Holdout использует 2 иных бивариатных шаблона и непересекающиеся исходные группы.

## Пример

| role             | query                                                                   | document                                                                                     |   label | verification_method   |
|:-----------------|:------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|--------:|:----------------------|
| positive         | Rewrite $\left(x + 1004 y\right)^{2}$ in an equivalent simplified form. | Rewrite $u^{2} + 2008 u v + 1008016 v^{2}$ in an equivalent simplified form.                 |       1 | symbolic_exact        |
| easy_1           | Rewrite $\left(x + 1004 y\right)^{2}$ in an equivalent simplified form. | Rewrite $\left(9 u + 32 v\right) \left(819 u + 4 v\right)$ in an equivalent simplified form. |       0 | symbolic_exact        |
| easy_2           | Rewrite $\left(x + 1004 y\right)^{2}$ in an equivalent simplified form. | Give a simplified expression equivalent to $236 u + 7538 v$.                                 |       0 | symbolic_exact        |
| medium           | Rewrite $\left(x + 1004 y\right)^{2}$ in an equivalent simplified form. | Rewrite $u^{2} + 2082 u v + 1083681 v^{2}$ in an equivalent simplified form.                 |       0 | symbolic_exact        |
| hard_generated_1 | Rewrite $\left(x + 1004 y\right)^{2}$ in an equivalent simplified form. | Rewrite $\left(u + 1005 v\right)^{2}$ in an equivalent simplified form.                      |       0 | symbolic_exact        |
| hard_generated_2 | Rewrite $\left(x + 1004 y\right)^{2}$ in an equivalent simplified form. | Simplify $x + 1004 y$.                                                                       |       0 | symbolic_exact        |
| hard_mined       | Rewrite $\left(x + 1004 y\right)^{2}$ in an equivalent simplified form. | Rewrite $\left(1244 x + y\right)^{2}$ in an equivalent simplified form.                      |       0 | symbolic_exact        |

## Проверки и утечки

Проверено 7000 supervised-пар, конфликтующих меток 0; пересечение source ID с MathNet dev 0; совпадение канонических сигнатур с прежними dev 0. LSH-аудит проверил 431000 пар-кандидатов: 40349 близких текстовых пар внутри контролируемого набора, 5 между train и holdout и 0 между контролируемым набором и прежними dev. Точные дубликаты исключены из индекса. Близость текста сама по себе не означает одинаковый математический смысл; используемые negative-пары дополнительно проверены символьно.

Проверки не исключают скрытые переводы реальных MathNet-задач, а LSH-аудит близких текстов не является полным семантическим доказательством независимости. Контроль шаблонов показывает отсутствие точного совпадения классов генератора с восемью прежними dev-шаблонами, но они разделяют базовые операции над полиномами.

## Побочные признаки

Три смыслово эквивалентные формулировки инструкции распределены независимо от роли документа; служебных маркеров роли в тексте нет. Положительные и отрицательные документы получают разные факторизованные и раскрытые формы. Распределение начала инструкции по метке:

|   label |   Give a simplified expression equivalent to  |   Rewrite  |   Simplify  |
|--------:|----------------------------------------------:|-----------:|------------:|
|       0 |                                          2040 |       1968 |        1992 |
|       1 |                                           329 |        352 |         319 |

Распределения длины и E5-cosine сохранены в `dataset_quality.json`; оставшийся риск — модель может распознать особенности восьми генераторных шаблонов и числовые диапазоны.

Весь пайплайн занял 90.9 с. Полные SHA-256, seed, ревизии и размеры файлов записаны в `data/processed/training/manifest.json`.

## Готовность к обучению

Набор пригоден для контролируемого пилота эффекта hard negatives на этих алгебраических классах. В supervised представлены изменения коэффициента, знака, степени и оператора; изменения ОДЗ и множеств решений пока не представлены как отдельные train-классы. Для вывода о MathNet и общего дообучения E5 разнообразия недостаточно: нужны экспертно проверенные олимпиадные пары и новые независимые типы задач. Этап 6 не обучает модель.
