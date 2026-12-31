"""Create two blank, method-blind ID-only review forms for the frozen 100 queries."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "article_followup/final_audit"
PRIVATE = ROOT / "article_followup/cache"
METHODS = ("math_bm25_notation", "e5_a", "rrf_all", "full_hybrid")
SEED = 20270102


def main() -> None:
    sample = json.loads(
        (ROOT / "article_followup/sample_ids.json").read_text(encoding="utf-8")
    )
    if len(sample) != len(set(sample)) != 100:
        raise ValueError("Random 100-query sample changed")
    ids_by_query = defaultdict(dict)
    for method in METHODS:
        folder = ROOT / "data/final_benchmark/official/rankings" / method
        for start in range(0, 15000, 200):
            frame = pd.read_parquet(
                folder / f"chunk_{start:05d}.parquet", columns=["query_id", "doc_ids"]
            )
            for row in frame.itertuples(index=False):
                if row.query_id in sample:
                    ids_by_query[row.query_id][method] = row.doc_ids[0]
    hard_gold = {}
    with (ROOT / "data/raw/mathnet_retrieve/hard/qrels/test.jsonl").open(
        encoding="utf-8"
    ) as stream:
        for line in stream:
            row = json.loads(line)
            if row["query-id"] in sample:
                hard_gold[row["query-id"]] = row["corpus-id"]
    if set(ids_by_query) != set(sample) or set(hard_gold) != set(sample):
        raise ValueError("Review candidates are incomplete")
    form = []
    origin = []
    rng = random.Random(SEED)
    for qid in sorted(sample):
        by_method = ids_by_query[qid]
        candidates = set(by_method.values()) | {hard_gold[qid]}
        ordered = sorted(candidates)
        rng.shuffle(ordered)
        for slot, doc_id in enumerate(ordered, 1):
            form.append(
                {
                    "query_id": qid,
                    "candidate_slot": slot,
                    "candidate_id": doc_id,
                    "source": "https://huggingface.co/datasets/ShadenA/MathNet-Retrieve",
                    "math_domain": "",
                    "relevance_class_0_to_3": "",
                    "abstain_unknown": "",
                    "error_cause": "",
                    "brief_rationale": "",
                    "reviewer_id": "",
                }
            )
            origin.append(
                {
                    "query_id": qid,
                    "candidate_slot": slot,
                    "methods_top1": "+".join(
                        m for m, d in by_method.items() if d == doc_id
                    ),
                    "published_hard_gold": doc_id == hard_gold[qid],
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)
    frame = pd.DataFrame(form)
    for label in ("A", "B"):
        frame.to_csv(OUT / f"reviewer_{label}_blind_form.csv", index=False)
    pd.DataFrame(origin).to_csv(PRIVATE / "reviewer_candidate_origin.csv", index=False)
    (OUT / "review_rubric.md").write_text(
        "# Слепая ручная проверка фиксированных 100 запросов\n\n"
        "Формы A/B содержат одинаковые пары ID в случайном порядке (seed 20270102), "
        "но не показывают метод, ранг или опубликованную метку. Тексты исследователь открывает "
        "из закреплённого легального источника по ID; сам пакет условий не распространяет. "
        "Метод выбора кандидатов: top-1 Math BM25 notation, E5-A, исходного RRF и "
        "полного гибрида плюс опубликованный Hard gold; дубликаты внутри запроса удалены. "
        "Приватная таблица происхождения хранится в исключённом из публикации `cache/`.\n\n"
        "Каждый рецензент независимо заполняет: предметную область (алгебра, геометрия, "
        "теория чисел, комбинаторика, смешанная, неизвестно); класс релевантности 0 — "
        "не связан, 1 — тематически связан без доказанной эквивалентности, 2 — похожий "
        "математический near miss, 3 — эквивалентен с обоснованием; `abstain_unknown` "
        "при невозможности решения, без принудительного класса; причину ошибки "
        "(число/знак, переформулировка, смена представления, парсер/формула, покрытие, "
        "fusion/reranker, неизвестно) и короткое обоснование. "
        "После независимого заполнения требуется согласование расхождений и только затем "
        "расчёт согласия. Сейчас ни одна ячейка экспертной метки не заполнена.\n",
        encoding="utf-8",
    )
    print(json.dumps({"queries": len(sample), "candidate_pairs": len(frame)}))


if __name__ == "__main__":
    main()
