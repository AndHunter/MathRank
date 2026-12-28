# Анализ ошибок итогового бенчмарка

Все подсчёты выполнены после сохранения и проверки 15 выдач на официальном корпусе. «Ошибка» означает отсутствие опубликованного gold-документа в top-K для конкретного уровня. Другие математически эквивалентные документы могут не быть размечены; совпадение одной формулы также не доказывает эквивалентности полной задачи.

## Взаимное дополнение и ухудшение

| Диагностическая группа (hard R@10) | Запросов |
| --- | --- |
| sparse_rescues_dense | 2738 |
| dense_rescues_sparse | 46 |
| symbolic_rescues_both | 379 |
| hybrid_loses_to_component | 2681 |
| reranker_improves_rrf | 223 |
| reranker_hurts_rrf | 898 |
| hybrid_near_miss_top1_and_hard_miss | 2445 |

Группы подсчитаны попарно на одних и тех же 15 000 query ID. `symbolic_rescues_both` требует, чтобы Symbolic нашёл hard gold в top-10, а Math BM25 и E5-C не нашли. `hybrid_loses_to_component` показывает потерю ранее найденного hard gold после объединения/переранжирования. `reranker_hurts_rrf` и `reranker_improves_rrf` сравнивают одни и те же кандидаты.

### Изменения выдачи за агрегированными метриками

| Модель 1 | Модель 2 | Разные top-100 | Разные top-10 | Разный top-1 |
| --- | --- | --- | --- | --- |
| ranker_math | full_hybrid | 0 | 0 | 0 |
| math_bm25_raw | math_bm25_notation | 6027 | 3218 | 107 |
| e5_b | e5_c | 15000 | 14992 | 10803 |

`ranker_math` и `full_hybrid` дали буквально одинаковый порядок для всех 15 000 запросов: дополнительный приоритет доказанной эквивалентности полной задачи не активировался в итоговой выдаче. Math BM25 raw и notation имеют близкие агрегированные метрики, но отличаются тысячами списков: одинаковый средний Recall не означает одинаковые найденные документы.

Math BM25 с сохранением нотации находит hard gold в top-10 у 18.75% запросов, E5-C — у 0.80%. RRF снижает показатель до 8.71%, полный hybrid — до 4.21%. Gold присутствует в фиксированном пуле 200 кандидатов у 37.05% запросов: часть ошибок вызвана отсутствием gold в пуле, а остальные — его положением после fusion/reranking. 2 738 запросов спасает sparse при провале E5-C, только 46 — E5-C при провале sparse. Это наблюдение на данном релизе, а не оценка причинной полезности отдельного признака.

## Сгенерированные near misses

| Система | Near miss top-1 | Near miss в top-10 | Другой известный эквивалент top-1 | Hard gold вне top-10 | Из них near miss в top-10 |
| --- | --- | --- | --- | --- | --- |
| tfidf_word | 13832 | 14777 | 662 | 14695 | 14476 |
| bm25 | 14013 | 14912 | 627 | 13431 | 13344 |
| math_bm25_raw | 13867 | 14877 | 864 | 12200 | 12090 |
| math_bm25_notation | 13851 | 14873 | 875 | 12188 | 12077 |
| math_bm25_variables | 13326 | 14864 | 1420 | 12596 | 12480 |
| frozen_e5 | 13983 | 14942 | 764 | 14782 | 14724 |
| e5_a | 13412 | 14926 | 1319 | 14440 | 14367 |
| e5_b | 2797 | 3767 | 601 | 14954 | 3731 |
| e5_c | 5766 | 7716 | 1049 | 14880 | 7602 |
| symbolic | 1447 | 3741 | 1417 | 14236 | 3120 |
| rrf_all | 9506 | 14770 | 1813 | 13693 | 13479 |
| ranker_text | 461 | 3129 | 360 | 14828 | 3009 |
| ranker_all_retrieval | 3994 | 5247 | 1614 | 14368 | 4757 |
| ranker_math | 2677 | 5369 | 1479 | 14368 | 4845 |
| full_hybrid | 2677 | 5369 | 1479 | 14368 | 4845 |

Near miss здесь распознан **только после ранжирования** по опубликованному суффиксу ID `query_id::nm::...` той же семьи. Эти ID не поступали в модель и не участвовали в tie-break. Семья и суффикс описывают процедуру генерации, а не независимую экспертную проверку неэквивалентности. Столбец другого известного эквивалента показывает easy/medium gold на первом месте при оценке hard: официальный hard qrel считает его отрицательным, дополнительный протокол — положительным.

![Near misses и hard R@10](figures/final_near_misses.png)

## Длина условия, конструкции и парсер

### Длина

| Группа | Модель | N | Hard R@10, % |
| --- | --- | --- | --- |
| Q1 shortest | e5_c | 3750 | 0.19 |
| Q2 | e5_c | 3750 | 0.32 |
| Q3 | e5_c | 3750 | 0.53 |
| Q4 longest | e5_c | 3750 | 2.16 |
| Q1 shortest | full_hybrid | 3750 | 3.71 |
| Q2 | full_hybrid | 3750 | 3.04 |
| Q3 | full_hybrid | 3750 | 3.92 |
| Q4 longest | full_hybrid | 3750 | 6.19 |
| Q1 shortest | math_bm25_notation | 3750 | 14.67 |
| Q2 | math_bm25_notation | 3750 | 16.16 |
| Q3 | math_bm25_notation | 3750 | 19.39 |
| Q4 longest | math_bm25_notation | 3750 | 24.77 |
| Q1 shortest | symbolic | 3750 | 4.75 |
| Q2 | symbolic | 3750 | 4.72 |
| Q3 | symbolic | 3750 | 4.77 |
| Q4 longest | symbolic | 3750 | 6.13 |

### Покрытие парсера

| Группа | Модель | N | Hard R@10, % |
| --- | --- | --- | --- |
| fully_parsed | e5_c | 3557 | 1.12 |
| none_supported | e5_c | 3506 | 1.43 |
| partly_parsed | e5_c | 7937 | 0.38 |
| fully_parsed | full_hybrid | 3557 | 5.31 |
| none_supported | full_hybrid | 3506 | 7.59 |
| partly_parsed | full_hybrid | 7937 | 2.23 |
| fully_parsed | math_bm25_notation | 3557 | 17.51 |
| none_supported | math_bm25_notation | 3506 | 19.77 |
| partly_parsed | math_bm25_notation | 7937 | 18.85 |
| fully_parsed | symbolic | 3557 | 9.87 |
| none_supported | symbolic | 3506 | 0.00 |
| partly_parsed | symbolic | 7937 | 5.20 |

### Лексические прокси конструкций

| Группа | Модель | N | Hard R@10, % |
| --- | --- | --- | --- |
| equation | e5_c | 6829 | 0.21 |
| equation | full_hybrid | 6829 | 2.72 |
| equation | math_bm25_notation | 6829 | 16.97 |
| equation | symbolic | 6829 | 4.76 |
| inequality | e5_c | 4084 | 0.39 |
| inequality | full_hybrid | 4084 | 2.99 |
| inequality | math_bm25_notation | 4084 | 20.08 |
| inequality | symbolic | 4084 | 5.34 |
| congruence | e5_c | 186 | 0.54 |
| congruence | full_hybrid | 186 | 1.61 |
| congruence | math_bm25_notation | 186 | 26.88 |
| congruence | symbolic | 186 | 4.30 |
| fraction | e5_c | 2762 | 0.25 |
| fraction | full_hybrid | 2762 | 5.07 |
| fraction | math_bm25_notation | 2762 | 18.94 |
| fraction | symbolic | 2762 | 6.92 |
| power_or_root | e5_c | 6096 | 0.16 |
| power_or_root | full_hybrid | 6096 | 3.71 |
| power_or_root | math_bm25_notation | 6096 | 20.39 |
| power_or_root | symbolic | 6096 | 5.64 |
| sum_or_product | e5_c | 10 | 0.00 |
| sum_or_product | full_hybrid | 10 | 0.00 |
| sum_or_product | math_bm25_notation | 10 | 20.00 |
| sum_or_product | symbolic | 10 | 20.00 |
| geometry_terms | e5_c | 1960 | 0.71 |
| geometry_terms | full_hybrid | 1960 | 3.67 |
| geometry_terms | math_bm25_notation | 1960 | 27.09 |
| geometry_terms | symbolic | 1960 | 2.96 |
| counting_terms | e5_c | 2300 | 1.74 |
| counting_terms | full_hybrid | 2300 | 6.17 |
| counting_terms | math_bm25_notation | 2300 | 22.09 |
| counting_terms | symbolic | 2300 | 6.30 |

Группы длины содержат по 3 750 запросов. Парсер проверяет синтаксис выделенных формул: `fully_parsed` означает, что все выделенные формулы поддержаны, `partly_parsed` — только часть, `none_supported` — ни одна. Это не оценка семантической корректности. Математические конструкции определены пересекающимися регулярными выражениями по тексту (например, `\frac`, `^`, геометрические слова); они не являются экспертной классификацией.

![Hard Recall@10 по длине](figures/final_by_length.png)

![Hard Recall@10 по покрытию парсера](figures/final_by_parser_status.png)

![Hard Recall@10 по прокси конструкций](figures/final_by_construction.png)

## Реальные примеры выдачи

`apm_0e71f2`: Math BM25 ставит hard gold на 5-е место, RRF — на 26-е, полный hybrid — на 80-е; top-1 гибрида относится к другой задаче. `arg_2002_ff5de2`: Symbolic ставит gold первым, RRF — 19-м, а CatBoost поднимает его на 3-е место. `apm_1990_c222d1`: RRF находит gold на 9-м месте, reranker опускает на 42-е, предпочитая лексически близкий вариант. `rus_2019_d99efd`: top-1 гибрида почти повторяет исходный текст, но помечен как near miss; hard gold не входит в top-100. Это согласуется с переносом обученного на контролируемой алгебре CatBoost на иные типы олимпиадных задач, но без экспертного разбора нельзя установить единственную причину ошибки для каждой пары.

### sparse_rescues_dense · `apm_0e71f2`

- Запрос: Let $p \geq 5$ be a prime and let $r$ be the number of ways of placing $p$ checkers on a $p \times p$ checkerboard so that not all checkers are in the same row (but they may all be in the sa…
- Hard gold (`apm_0e71f2::eq::hard`): A digital display consists of a $p \times p$ grid of pixels, where $p \geq 5$ is a prime. A 'configuration' is defined by activating exactly $p$ pixels. A configuration is called 'invalid' i…
- Hard gold rank: Math BM25 5, E5-C 0, Symbolic 0, RRF 26, Hybrid 80 (0 = вне top-100).
- Top-1 полного hybrid: Sei $m \geq 5$ eine Ganzzahl. Ein Geschäft bietet Jonglierbälle in $m$ verschiedenen Farbvarianten an. Jedes von $m+1$ Kindern erwirbt drei Jonglierbälle in drei unterschiedlichen Farben, wo…

### sparse_rescues_dense · `apm_1989_ab9780`

- Запрос: Let $S$ be a set consisting of $m$ pairs $(a, b)$ of positive integers with the property that $1 \leq a < b \leq n$. Show that there are at least $$ 4m \frac{\left(m-\frac{n^{2}}{4}\right)}{…
- Hard gold (`apm_1989_ab9780::eq::hard`): A logistics network connects $n$ distribution centers using $m$ unique bidirectional transport lanes. A 'redundancy cell' is defined as a cluster of three centers where each pair in the clus…
- Hard gold rank: Math BM25 5, E5-C 0, Symbolic 0, RRF 18, Hybrid 97 (0 = вне top-100).
- Top-1 полного hybrid: Vind alle natuurlijke getallen $n \geq 3$ waarvoor er onderling verschillende reële getallen $x_{1}, x_{2}, \ldots, x_{n}$ bestaan, zodanig dat de $\frac{n(n-1)}{2}$ sommen $x_{i}+x_{j}$ ($1…

### dense_rescues_sparse · `arg_2009_13ed23`

- Запрос: Sea $P$ el número que se obtiene al multiplicar los factoriales de los primeros 2008 enteros positivos: $$ P = (1!)(2!)(3!) \ldots (2007!)(2008!) $$ Determinar si es posible cancelar uno de …
- Hard gold (`arg_2009_13ed23::eq::hard`): En un tablero hay una lámpara por cada número primo $p$. Para cada entero $t=1,2,\ldots,2008$, se ejecuta la siguiente acción: por cada primo $p$ se pulsa su interruptor exactamente $\left\l…
- Hard gold rank: Math BM25 0, E5-C 4, Symbolic 0, RRF 11, Hybrid 0 (0 = вне top-100).
- Top-1 полного hybrid: Fie $G$ un grup și $x, y \in G$ cu proprietatea că ord $(x)=3$, $y^{4}=e$, $x y=y^{3} x$. Să se arate că dacă $y \in G \setminus \{e\}$ atunci ord $(y)=2$ și $x y=y x$.

### dense_rescues_sparse · `arg_2023_0417a3`

- Запрос: The 400-digit number $N = 20232023\ldots2023$, which is formed by 100 copies of $2023$, is written on a blackboard. Lionel has to erase some of the digits of $N$ in such a way that the resul…
- Hard gold (`arg_2023_0417a3::eq::hard`): A scribe is commissioned to carve a 400-digit number into a stone monument, consisting of the sequence '2023' repeated 100 times. However, the high priest requires the final number to be 'bl…
- Hard gold rank: Math BM25 14, E5-C 5, Symbolic 0, RRF 6, Hybrid 75 (0 = вне top-100).
- Top-1 полного hybrid: Félix souhaite colorier les entiers de $1$ à $2023$ tels que si $a, b$ sont deux entiers distincts entre $1$ et $2023$ et $a$ divise $b$, alors $a$ et $b$ sont de couleur différentes. Quel e…

### symbolic_rescues_both · `apm_2005_00a9c6`

- Запрос: Let $a$, $b$ and $c$ be positive real numbers such that $a b c = 8$. Prove that $$ \frac{a^{2}}{\sqrt{\left(1+a^{3}\right)\left(1+b^{3}\right)}} + \frac{b^{2}}{\sqrt{\left(1+b^{3}\right)\lef…
- Hard gold (`apm_2005_00a9c6::eq::hard`): Alice, Bob, and Carol are assigned positive real numbers $a$, $b$, and $c$ respectively, such that the product of their numbers is exactly $8$. Each person calculates a 'link value' to the n…
- Hard gold rank: Math BM25 0, E5-C 0, Symbolic 6, RRF 29, Hybrid 35 (0 = вне top-100).
- Top-1 полного hybrid: Suppose $x, y,$ and $z$ are positive real numbers such that their product $xyz$ is $8$. Show that $$\frac{x^{2}}{\sqrt{(1+x^{3})(1+y^{3})}} + \frac{y^{2}}{\sqrt{(1+y^{3})(1+z^{3})}} + \frac{…

### symbolic_rescues_both · `arg_2002_ff5de2`

- Запрос: Decidir si es posible colocar $99$ cuadrados de $3 \times 3$ en un tablero de $48 \times 48$ de modo que cada cuadrado cubra exactamente $9$ casillas del tablero y que no quede lugar en el t…
- Hard gold (`arg_2002_ff5de2::eq::hard`): A $48 \times 48$ meter square courtyard is paved with $1 \times 1$ meter stones. An architect wants to install 99 identical $3 \times 3$ meter art installations, each aligned with the stones…
- Hard gold rank: Math BM25 0, E5-C 0, Symbolic 1, RRF 19, Hybrid 3 (0 = вне top-100).
- Top-1 полного hybrid: Consider the set $M = \{1,2,3,4,6,8,12,16,24,48\}$ and all of its four-element subsets. Denote by $n$ the number of these subsets such that the product of their elements is greater than $230…

### hybrid_loses_to_component · `apm_0e71f2`

- Запрос: Let $p \geq 5$ be a prime and let $r$ be the number of ways of placing $p$ checkers on a $p \times p$ checkerboard so that not all checkers are in the same row (but they may all be in the sa…
- Hard gold (`apm_0e71f2::eq::hard`): A digital display consists of a $p \times p$ grid of pixels, where $p \geq 5$ is a prime. A 'configuration' is defined by activating exactly $p$ pixels. A configuration is called 'invalid' i…
- Hard gold rank: Math BM25 5, E5-C 0, Symbolic 0, RRF 26, Hybrid 80 (0 = вне top-100).
- Top-1 полного hybrid: Sei $m \geq 5$ eine Ganzzahl. Ein Geschäft bietet Jonglierbälle in $m$ verschiedenen Farbvarianten an. Jedes von $m+1$ Kindern erwirbt drei Jonglierbälle in drei unterschiedlichen Farben, wo…

### hybrid_loses_to_component · `apm_1989_ab9780`

- Запрос: Let $S$ be a set consisting of $m$ pairs $(a, b)$ of positive integers with the property that $1 \leq a < b \leq n$. Show that there are at least $$ 4m \frac{\left(m-\frac{n^{2}}{4}\right)}{…
- Hard gold (`apm_1989_ab9780::eq::hard`): A logistics network connects $n$ distribution centers using $m$ unique bidirectional transport lanes. A 'redundancy cell' is defined as a cluster of three centers where each pair in the clus…
- Hard gold rank: Math BM25 5, E5-C 0, Symbolic 0, RRF 18, Hybrid 97 (0 = вне top-100).
- Top-1 полного hybrid: Vind alle natuurlijke getallen $n \geq 3$ waarvoor er onderling verschillende reële getallen $x_{1}, x_{2}, \ldots, x_{n}$ bestaan, zodanig dat de $\frac{n(n-1)}{2}$ sommen $x_{i}+x_{j}$ ($1…

### reranker_improves_rrf · `arg_2002_ff5de2`

- Запрос: Decidir si es posible colocar $99$ cuadrados de $3 \times 3$ en un tablero de $48 \times 48$ de modo que cada cuadrado cubra exactamente $9$ casillas del tablero y que no quede lugar en el t…
- Hard gold (`arg_2002_ff5de2::eq::hard`): A $48 \times 48$ meter square courtyard is paved with $1 \times 1$ meter stones. An architect wants to install 99 identical $3 \times 3$ meter art installations, each aligned with the stones…
- Hard gold rank: Math BM25 0, E5-C 0, Symbolic 1, RRF 19, Hybrid 3 (0 = вне top-100).
- Top-1 полного hybrid: Consider the set $M = \{1,2,3,4,6,8,12,16,24,48\}$ and all of its four-element subsets. Denote by $n$ the number of these subsets such that the product of their elements is greater than $230…

### reranker_improves_rrf · `arg_2003_99a801`

- Запрос: Cada casilla de un tablero de $3 \times 3$ contiene un botón luminoso que puede estar apagado o prendido. Al apretar el botón del centro cambia el estado de sus ocho vecinos pero no de él mi…
- Hard gold (`arg_2003_99a801::eq::hard`): Nine monks are seated in a $3 \times 3$ square for a ritual, each holding a candle that is either lit or unlit. If the Abbot (seated in the center) rings his bell, every other monk toggles t…
- Hard gold rank: Math BM25 0, E5-C 0, Symbolic 11, RRF 36, Hybrid 2 (0 = вне top-100).
- Top-1 полного hybrid: An architect designs a feature wall using nine rectangular glass tiles arranged in a $3 \times 3$ array. Each tile has a specific height $h_{i,j} > 0$. The architect requires that the total …

### reranker_hurts_rrf · `apm_1990_c222d1`

- Запрос: A set of $1990$ persons is divided into non-intersecting subsets in such a way that (a) no one in a subset knows all the others in the subset; (b) among any three persons in a subset, there …
- Hard gold (`apm_1990_c222d1::eq::hard`): A network of 1990 agents is divided into several isolated cells. Within each cell, the following protocols are observed: (a) no agent in a cell is acquainted with every other agent in that s…
- Hard gold rank: Math BM25 5, E5-C 0, Symbolic 0, RRF 9, Hybrid 42 (0 = вне top-100).
- Top-1 полного hybrid: Suppose a group of $1990$ individuals is partitioned into disjoint subsets such that: (a) for every subset, no member knows every other member of that subset; (b) for any three members in a …

### reranker_hurts_rrf · `apm_2003_9d299c`

- Запрос: Let $k \geq 14$ be an integer, and let $p_{k}$ be the largest prime number which is strictly less than $k$. You may assume that $p_{k} \geq 3k/4$. Let $n$ be a composite integer. Prove: a. i…
- Hard gold (`apm_2003_9d299c::eq::hard`): An automated script processes an input $n$ as follows: it checks if $n$ is composite, then calculates the product $P = \prod_{i=1}^{n-k} i$. For a fixed $k \ge 14$ and $p$ being the largest …
- Hard gold rank: Math BM25 5, E5-C 0, Symbolic 0, RRF 9, Hybrid 69 (0 = вне top-100).
- Top-1 полного hybrid: Let $k \in \mathbb{Z}$ with $k \geq 14$, and define $p_{k} = \max \{ p \in \mathbb{P} : p < k \}$. Given $p_{k} \geq \frac{3}{4}k$, let $n$ be a composite integer. Show that: a. $n - k < 2p_…

### hybrid_near_miss_top1_and_hard_miss · `rus_2019_d99efd`

- Запрос: 24 students attend a mathematical circle. For any team consisting of 6 students, the teacher considers it to be either good or OK. For the tournament of mathematical battles, the teacher wan…
- Hard gold (`rus_2019_d99efd::eq::hard`): A jeweler has 24 unique gemstones. Any set of 6 gemstones can be mounted into a 'cluster' which is then appraised as either 'Premium' or 'Standard'. The jeweler discovers a curious property …
- Hard gold rank: Math BM25 31, E5-C 0, Symbolic 0, RRF 90, Hybrid 0 (0 = вне top-100).
- Top-1 полного hybrid: 24 students attend a mathematical circle. For any team consisting of 6 students, the teacher considers it to be either good or OK. The teacher wants to partition all the students into 4 team…

### hybrid_near_miss_top1_and_hard_miss · `sau_2021_732901`

- Запрос: Let $ABC$ be a triangle with incircle $(I)$, tangent to $BC$, $CA$, $AB$ at $D$, $E$, $F$ respectively. On the line $DF$, take points $M$, $P$ such that $CM \parallel AB$, $AP \parallel BC$.…
- Hard gold (`sau_2021_732901::eq::hard`): A triangular park $ABC$ features a circular fountain $(I)$ that is tangent to the boundary fences $BC$, $CA$, and $AB$ at the points $D$, $E$, and $F$ respectively. A surveyor identifies two…
- Hard gold rank: Math BM25 6, E5-C 0, Symbolic 0, RRF 18, Hybrid 37 (0 = вне top-100).
- Top-1 полного hybrid: Let $ABC$ be a triangle with incircle $(I)$, tangent to $BC, CA, AB$ at $D, E, F$ respectively. Let $M, P$ be on $DF$ and $N, Q$ be on $DE$ such that $CM, BN, AP, AQ$ are all parallel to $BC…

Примеры выбраны детерминированно по первым двум query ID в каждой группе, а не для максимального эффекта. Полные тексты и все top-1 доступны в `final_error_examples.csv`; все индивидуальные метрики — в `final_per_query/`. Неподтверждённые 152 реальные пары этапа 6 не использовались как экспертные qrels.
