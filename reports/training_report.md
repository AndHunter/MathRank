# Этап 7: дообучение multilingual E5-small

## Протокол

A/B/C обучены независимо от одинаковых закреплённых весов. Каждый запуск использует 896 train-групп, 104 группы внутренней валидации, один положительный и два программно проверенных отрицательных документа на запрос. Общие параметры: AdamW, 2e-5, temperature 0.05, effective batch 16, 1 эпоха и 56 обновлений. Другие документы батча не включаются в знаменатель InfoNCE. Чекпоинты выбраны только по внутренней validation loss на шагах 28/56. Выполнен один seed из-за ограниченного вычислительного бюджета.

Фактическое время обновлений и внутренней валидации по логам: A 30.5 с, B 29.8 с, C 30.0 с. Validation loss между A/B/C напрямую не сравнивается, поскольку отрицательные примеры различаются.

Официальный MathNet-Retrieve не использовался. Holdout из 80 групп не участвовал в выборе гиперпараметров и чекпоинтов. Выбор энкодера для следующего этапа заранее определён как максимум среднего MRR@10 двух прежних dev-наборов; holdout показан после выбора.

## Результаты

| dataset_id      | model_id   |   hit@1 |   recall@5 |   recall@10 |   recall@100 |   mrr@10 |   ndcg@10 |   mean_margin |   positive_above_negative_rate |   latency_p95_ms |
|:----------------|:-----------|--------:|-----------:|------------:|-------------:|---------:|----------:|--------------:|-------------------------------:|-----------------:|
| original_120    | frozen_e5  |   0     |      0.158 |       0.2   |        0.483 |    0.049 |     0.085 |        -0.046 |                          0.204 |           21.932 |
| supplemental_80 | frozen_e5  |   0     |      0     |       0.037 |        0.7   |    0.005 |     0.012 |        -0.021 |                          0.181 |           22.443 |
| holdout_80      | frozen_e5  |   0     |      0.013 |       0.025 |        0.487 |    0.004 |     0.009 |        -0.029 |                          0.2   |           21.845 |
| original_120    | A_random   |   0.008 |      0.258 |       0.433 |        0.683 |    0.117 |     0.191 |        -0.043 |                          0.429 |           20.613 |
| supplemental_80 | A_random   |   0     |      0.188 |       0.237 |        0.463 |    0.083 |     0.12  |        -0.059 |                          0.281 |           20.939 |
| holdout_80      | A_random   |   0     |      0.237 |       0.388 |        0.625 |    0.098 |     0.166 |        -0.097 |                          0.237 |           20.995 |
| original_120    | B_hard     |   0.117 |      0.15  |       0.2   |        0.383 |    0.132 |     0.147 |         0.056 |                          0.792 |           21.045 |
| supplemental_80 | B_hard     |   0.025 |      0.15  |       0.237 |        0.9   |    0.076 |     0.113 |         0.105 |                          0.931 |           20.683 |
| holdout_80      | B_hard     |   0.175 |      0.3   |       0.338 |        0.65  |    0.229 |     0.255 |         0.152 |                          0.744 |           23.446 |
| original_120    | C_mixed    |   0.167 |      0.275 |       0.333 |        0.492 |    0.201 |     0.231 |        -0.03  |                          0.438 |           20.756 |
| supplemental_80 | C_mixed    |   0.1   |      0.175 |       0.225 |        0.75  |    0.132 |     0.154 |         0.02  |                          0.713 |           21.94  |
| holdout_80      | C_mixed    |   0.125 |      0.325 |       0.35  |        0.537 |    0.203 |     0.239 |         0.049 |                          0.606 |           21.116 |

![Training loss](figures/51_finetuning_loss.png)

![MRR comparison](figures/52_finetuning_quality.png)

![Margins](figures/53_finetuning_margins.png)

## Исследовательские вопросы

- A_random против frozen: средний MRR@10 двух dev 0.100 против 0.027 (разница +0.072).
- B_hard против frozen: средний MRR@10 двух dev 0.104 против 0.027 (разница +0.076).
- C_mixed против frozen: средний MRR@10 двух dev 0.166 против 0.027 (разница +0.139).
- B против A: разница среднего dev MRR@10 +0.004. Смешанный C относительно B: +0.063.
- original_120: overlap распределений cosine positive/negative frozen 0.558, A 0.546, B 0.563, C 0.708 (меньше — лучшее разделение на данном наборе).
- supplemental_80: overlap распределений cosine positive/negative frozen 0.738, A 0.531, B 0.375, C 0.506 (меньше — лучшее разделение на данном наборе).
- holdout_80: overlap распределений cosine positive/negative frozen 0.538, A 0.569, B 0.506, C 0.700 (меньше — лучшее разделение на данном наборе).
- Выбранный по двум dev энкодер: **C_mixed**. На новом holdout его MRR@10 0.203 против frozen 0.004. Это проверка двух новых бивариатных шаблонов, а не переноса на олимпиадную математику.

## Неопределённость сравнения

Парный bootstrap по ID запросов, 10 000 повторов и 95% интервалы для разницы MRR@10:

| dataset_id      | first    | second    |   mrr_at_10_difference |   ci95_low |   ci95_high |   bootstrap_repeats |   queries |
|:----------------|:---------|:----------|-----------------------:|-----------:|------------:|--------------------:|----------:|
| holdout_80      | A_random | frozen_e5 |                  0.094 |      0.062 |       0.128 |               10000 |        80 |
| holdout_80      | B_hard   | frozen_e5 |                  0.225 |      0.148 |       0.308 |               10000 |        80 |
| holdout_80      | C_mixed  | frozen_e5 |                  0.199 |      0.129 |       0.274 |               10000 |        80 |
| holdout_80      | B_hard   | A_random  |                  0.131 |      0.055 |       0.21  |               10000 |        80 |
| holdout_80      | C_mixed  | B_hard    |                 -0.026 |     -0.104 |       0.054 |               10000 |        80 |
| original_120    | A_random | frozen_e5 |                  0.067 |      0.05  |       0.087 |               10000 |       120 |
| original_120    | B_hard   | frozen_e5 |                  0.082 |      0.037 |       0.133 |               10000 |       120 |
| original_120    | C_mixed  | frozen_e5 |                  0.151 |      0.103 |       0.202 |               10000 |       120 |
| original_120    | B_hard   | A_random  |                  0.015 |     -0.034 |       0.067 |               10000 |       120 |
| original_120    | C_mixed  | B_hard    |                  0.069 |      0.014 |       0.125 |               10000 |       120 |
| supplemental_80 | A_random | frozen_e5 |                  0.078 |      0.044 |       0.114 |               10000 |        80 |
| supplemental_80 | B_hard   | frozen_e5 |                  0.07  |      0.034 |       0.116 |               10000 |        80 |
| supplemental_80 | C_mixed  | frozen_e5 |                  0.127 |      0.065 |       0.198 |               10000 |        80 |
| supplemental_80 | B_hard   | A_random  |                 -0.007 |     -0.049 |       0.036 |               10000 |        80 |
| supplemental_80 | C_mixed  | B_hard    |                  0.056 |      0.009 |       0.111 |               10000 |        80 |

Интервалы отражают только вариацию запросов в данных наборах; один seed обучения и малое число шаблонов остаются отдельными источниками неопределённости.

## По шаблонам

### original_120

| task_kind         |   A_random |   B_hard |   C_mixed |   frozen_e5 |
|:------------------|-----------:|---------:|----------:|------------:|
| expansion         |      0     |    0     |     0     |       0     |
| linear_equation   |      0.144 |    0     |     0.08  |       0     |
| linear_inequality |      0     |    0     |     0     |       0     |
| rational_domain   |      0.323 |    0.528 |     0.722 |       0.198 |

![Template MRR](figures/54_original_by_template.png)

### supplemental_80

| task_kind              |   A_random |   B_hard |   C_mixed |   frozen_e5 |
|:-----------------------|-----------:|---------:|----------:|------------:|
| absolute_interval      |      0.022 |    0.078 |     0     |       0.015 |
| linear_system          |      0.308 |    0.224 |     0.528 |       0.005 |
| quadratic_roots        |      0     |    0     |     0     |       0     |
| trigonometric_identity |      0     |    0     |     0     |       0     |

![Template MRR](figures/55_supplemental_by_template.png)

### holdout_80

| task_kind                      |   A_random |   B_hard |   C_mixed |   frozen_e5 |
|:-------------------------------|-----------:|---------:|----------:|------------:|
| difference_of_binomial_squares |      0     |    0     |     0     |       0     |
| mixed_quadratic_shift          |      0.196 |    0.458 |     0.406 |       0.008 |

![Template MRR](figures/56_holdout_by_template.png)

Пример original_120: запрос `Simplify $\frac{(x+58)(x+186)}{x+58}$ for $x\ne -58$.`. Frozen top-1: `Simplify $x+186$ for $x\ne 58$.`; C_mixed top-1: `For $z\ne -58$, simplify $z+186$.`. Gold: `For $z\ne -58$, simplify $z+186$.`.

Пример supplemental_80: запрос `Find real $(x,z)$ satisfying $x+z=94$ and $2x-z=149$.`. Frozen top-1: `Find real $(x,z)$ satisfying $x+z=94$ and $2x-z=150$.`; C_mixed top-1: `Find real $(u,v)$ satisfying $3u=243$ and $u+v=94$.`. Gold: `Find real $(u,v)$ satisfying $3u=243$ and $u+v=94$.`.

Пример holdout_80: запрос `Simplify $28 x + \left(x + 3 y\right) \left(876 x - 22 y\right)$.`. Frozen top-1: `Simplify $28 x + \left(x + 3 y\right) \left(877 x - 22 y\right)$.`; C_mixed top-1: `Simplify $876 u^{2} + 2606 u v + 28 u - 66 v^{2}$.`. Gold: `Simplify $876 u^{2} + 2606 u v + 28 u - 66 v^{2}$.`.

## Ограничения и признаки переобучения

Для выбранного C_mixed MRR@10 остаётся нулевым на шаблонах original: expansion, linear_inequality; supplemental: absolute_interval, quadratic_roots, trigonometric_identity; holdout: difference_of_binomial_squares. Это показывает, что улучшение сосредоточено неравномерно.

На holdout B_hard достиг MRR@10 0.229, а выбранный по dev C_mixed — 0.203. Результат holdout не меняет заранее зафиксированный выбор.

На двух прежних dev 95% интервалы разницы B−A включают ноль; интервалы C−B выше нуля. Это относится к вариации запросов, при одном seed обучения.

Ближайшие структурные train-шаблоны для holdout: difference_of_binomial_squares: bilinear_product (0.773); mixed_quadratic_shift: distributed_linear (0.625). Новые названия и непересекающиеся исходные группы не устраняют это сходство операций.

Распределения cosine не разделились равномерно: высокий MRR и положительный margin могут расходиться, потому что retrieval учитывает конкуренцию со всем корпусом, а margin — только известные отрицательные документы своей группы.

Один seed и одна эпоха не дают надёжной оценки дисперсии. Внутренняя validation использует те же восемь генераторных классов, что и train; holdout содержит два новых шаблона, но все они принадлежат близкому классу бивариатной алгебры. Улучшение на знакомых шаблонах при отсутствии улучшения на прежних dev или holdout следует трактовать как признак узкой адаптации. Непроверенные олимпиадные пары не использовались ни для обучения, ни для оценки.

Индексы в таблице измеряют только сохранённые векторы, без весов энкодера; веса находятся в `data/checkpoints/stage7/` и исключены из Git. Время первого построения индекса включает загрузку модели, последующих — нет. Все логи, SHA и ревизии находятся в `reports/finetuning_manifest.json` и `reports/training_runs/`.
