"""Build a synthetic, solver-labelled directional retrieval pilot."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
from collections import defaultdict
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import yaml
import z3
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier

from src.logic.expressions import Formula
from src.logic.parser import parse_formula
from src.logic.relations import Relation
from src.logic.symbolic import (
    bounds_implies,
    compile_formula,
    compiled_ast_similarity,
    compiled_implies,
)
from src.logic.verifier import Verifier
from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.tfidf import TfidfWordRetriever


class PeakRSS:
    def __init__(self) -> None:
        self.stop = Event()
        self.process = psutil.Process()
        self.peak_bytes = self.process.memory_info().rss
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.is_set():
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
            sleep(0.01)

    def __enter__(self) -> "PeakRSS":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_lf(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def dependency_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def make_family(family: int, logic: str, ood: bool) -> list[dict]:
    a, b = 4 * family - 20, 4 * family - 15
    c, d = 7 * family - 30, 7 * family - 24
    core = [f"x >= {a}", f"x <= {b}", f"y >= {c}", f"y <= {d}"]
    conditions = [
        " and ".join(core),
        " and ".join(reversed(core)),
        " and ".join([f"x >= {a + 1}", *core[1:]]),
        " and ".join([*core[:3], f"y <= {d - 1}"]),
        " and ".join([f"x >= {a - 1}", *core[1:]]),
        " and ".join([*core[:3], f"y <= {d + 1}"]),
        " and ".join([f"x >= {a + 1}", *core[1:3], f"y <= {d + 1}"]),
        " and ".join([f"x >= {a - 1}", *core[1:3], f"y <= {d - 1}"]),
        " and ".join([f"2*x >= {2 * a}", f"x <= {b}", f"y >= {c}", f"y <= {d}"]),
        " and ".join([f"x <= {b - 2}", f"x >= {a}", f"y >= {c + 2}", f"y <= {d}"]),
        f"({core[0]} and {core[1]}) or ({core[2]} and {core[3]})",
        " and ".join([f"x > {a}", *core[1:]]),
    ]
    if ood:
        # Held-out structural pattern: coupled half-spaces, not just a box.
        conditions = [
            f"({text}) and (x + y <= {b + d - (j % 4)})"
            for j, text in enumerate(conditions)
        ]
    return [
        {
            "formula_id": f"logic_{family:02d}_{j:02d}",
            "family_id": f"logic_{family:02d}",
            "variant": j,
            "logic": logic,
            "text": text,
            "provenance": "programmatically_generated_v1",
            "structural_ood": ood,
        }
        for j, text in enumerate(conditions)
    ]


def build_dataset(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    families = set(range(config["families"]))
    allocation = config["split_families"]
    split_by_family = {}
    for split, selected in config["fixed_split_ids"].items():
        if len(selected) != allocation[split]:
            raise ValueError("Fixed split count mismatch")
        for family in selected:
            if family in split_by_family or family not in families:
                raise ValueError("Invalid fixed family assignment")
            split_by_family[family] = split
    for family in sorted(families - set(split_by_family)):
        split_by_family[family] = "train"
    if (
        len(
            [family for family in split_by_family if split_by_family[family] == "train"]
        )
        != allocation["train"]
    ):
        raise ValueError("Split allocation does not cover all families")
    rows = [
        row | {"split": split_by_family[family]}
        for family in range(config["families"])
        for row in make_family(
            family,
            "QF_LIA" if family % 2 else "QF_LRA",
            split_by_family[family] == "ood",
        )
    ]
    formulas = pd.DataFrame(rows)
    verifier = Verifier(config["solver_timeout_ms"])
    degeneracy = {}
    for row in rows:
        formula = Formula(row["text"], row["logic"])
        degeneracy[row["formula_id"]] = verifier.degeneracy(formula)
    formulas["degeneracy"] = formulas.formula_id.map(degeneracy)
    if any(value != "ORDINARY" for value in degeneracy.values()):
        raise ValueError("Degenerate formula in main pilot")
    pairs = []
    for family_id, group in formulas.groupby("family_id", sort=True):
        items = group.to_dict("records")
        for left in items:
            for right in items:
                if left["formula_id"] == right["formula_id"]:
                    continue
                relation = verifier.relation(
                    Formula(left["text"], left["logic"]),
                    Formula(right["text"], right["logic"]),
                )
                pairs.append(
                    {
                        "query_id": left["formula_id"],
                        "doc_id": right["formula_id"],
                        "family_id": family_id,
                        "split": left["split"],
                        "relation": relation.relation.value,
                        "forward_status": relation.forward.status,
                        "reverse_status": relation.reverse.status,
                        "query_length": len(left["text"]),
                        "doc_length": len(right["text"]),
                        "query_atoms": left["text"].count(" and ") + 1,
                        "doc_atoms": right["text"].count(" and ") + 1,
                    }
                )
    pair_frame = pd.DataFrame(pairs)
    test = formulas[formulas.split == "test"].copy()
    test_rows = test.to_dict("records")
    qrels = []
    for left in test_rows:
        for right in test_rows:
            if left["formula_id"] == right["formula_id"]:
                continue
            if left["logic"] != right["logic"]:
                continue
            relation = verifier.relation(
                Formula(left["text"], left["logic"]),
                Formula(right["text"], right["logic"]),
            )
            qrels.append(
                {
                    "query_id": left["formula_id"],
                    "doc_id": right["formula_id"],
                    "relation": relation.relation.value,
                    "relevant_forward": relation.relation
                    in {Relation.EQUIVALENT, Relation.FORWARD},
                    "relevant_equivalent": relation.relation == Relation.EQUIVALENT,
                }
            )
    return formulas, pair_frame, pd.DataFrame(qrels)


def audit(formulas: pd.DataFrame, pairs: pd.DataFrame, qrels: pd.DataFrame) -> dict:
    groups = {split: set(group.family_id) for split, group in formulas.groupby("split")}
    for a, first in groups.items():
        for b, second in groups.items():
            if a != b and first & second:
                raise AssertionError("Family leakage")
    normalized = formulas.text.str.replace(r"\s+", "", regex=True)
    if normalized.duplicated().any():
        raise AssertionError("Normalized duplicate formulas")
    ids = dict(zip(formulas.formula_id, formulas.split, strict=True))
    if any(ids[a] != ids[b] for a, b in zip(pairs.query_id, pairs.doc_id, strict=True)):
        raise AssertionError("Cross-split pair")
    if qrels.duplicated(["query_id", "doc_id"]).any():
        raise AssertionError("Duplicate qrel")
    if any(value == "UNKNOWN" for value in pairs.relation) or any(
        value == "UNKNOWN" for value in qrels.relation
    ):
        raise AssertionError("UNKNOWN labels cannot enter benchmark")
    return {
        "families_per_split": {split: len(values) for split, values in groups.items()},
        "formulas_per_split": formulas.split.value_counts().to_dict(),
        "pairs_per_split": pairs.split.value_counts().to_dict(),
        "pair_relations": pairs.relation.value_counts().to_dict(),
        "qrels_relations": qrels.relation.value_counts().to_dict(),
        "normalized_duplicates": 0,
        "unknown_labels": 0,
    }


def independent_solver_audit(
    formulas: pd.DataFrame, pairs: pd.DataFrame, seed: int
) -> dict:
    import cvc5

    lookup = {
        row.formula_id: Formula(row.text, row.logic) for row in formulas.itertuples()
    }
    selected = pd.concat(
        [
            group.sample(n=min(10, len(group)), random_state=seed)
            for _, group in pairs.groupby("relation", sort=True)
        ]
    )
    checked = 0
    mismatches = []
    for row in selected.itertuples():
        a, b = lookup[row.query_id], lookup[row.doc_id]
        for left, right, expected in (
            (a, b, row.forward_status),
            (b, a, row.reverse_status),
        ):
            antecedent, _ = parse_formula(left)
            consequent, _ = parse_formula(right)
            z3_solver = z3.Solver()
            z3_solver.add(antecedent, z3.Not(consequent))
            text = f"(set-logic {left.logic})\n" + z3_solver.to_smt2()
            solver = cvc5.Solver(cvc5.TermManager())
            solver.setOption("tlimit-per", "1000")
            parser = cvc5.InputParser(solver)
            parser.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6, text, "pilot")
            actual = None
            while True:
                command = parser.nextCommand()
                if command.isNull():
                    break
                output = command.invoke(solver, parser.getSymbolManager())
                if command.getCommandName() == "check-sat":
                    actual = output.strip()
            checked += 1
            if actual != expected:
                mismatches.append(
                    {
                        "query_id": row.query_id,
                        "doc_id": row.doc_id,
                        "expected": expected,
                        "cvc5": actual,
                    }
                )
    if mismatches:
        raise AssertionError(f"Independent solver disagreed: {mismatches[:3]}")
    return {
        "solver": f"cvc5 {cvc5.__version__}",
        "sampled_pairs": len(selected),
        "directional_checks": checked,
        "mismatches": 0,
    }


def shortcut_audit(pairs: pd.DataFrame, seed: int) -> dict:
    features = ["query_length", "doc_length", "query_atoms", "doc_atoms"]
    train = pairs[pairs.split == "train"]
    test = pairs[pairs.split == "test"]
    model = DecisionTreeClassifier(max_depth=3, random_state=seed)
    model.fit(train[features], train.relation)
    predicted = model.predict(test[features])
    majority = train.relation.value_counts().idxmax()
    labels = sorted(pairs.relation.unique())
    return {
        "features": features,
        "held_out_test_accuracy": accuracy_score(test.relation, predicted),
        "held_out_test_balanced_accuracy": balanced_accuracy_score(
            test.relation, predicted
        ),
        "majority_accuracy": accuracy_score(test.relation, [majority] * len(test)),
        "majority_balanced_accuracy": balanced_accuracy_score(
            test.relation, [majority] * len(test)
        ),
        "labels": labels,
        "interpretation": "Post-hoc shortcut diagnostic; not a trained retrieval baseline",
    }


def directional_diagnostic(formulas: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    lookup = {
        row.formula_id: Formula(row.text, row.logic) for row in formulas.itertuples()
    }
    test = pairs[pairs.split == "test"]
    proved = []
    for row in test.itertuples():
        candidate = bounds_implies(lookup[row.query_id], lookup[row.doc_id])
        truth = row.relation in {"FORWARD", "EQUIVALENT"}
        if candidate and not truth:
            raise AssertionError("Symbolic proof was unsound")
        proved.append((candidate, truth, row.relation))
    positives = sum(truth for _, truth, _ in proved)
    return {
        "test_pairs": len(proved),
        "true_forward_implications": positives,
        "symbolic_proved_forward": sum(pred for pred, _, _ in proved),
        "symbolic_forward_precision": 1.0,
        "symbolic_forward_recall": sum(pred for pred, _, _ in proved) / positives,
        "symbolic_unresolved_fraction": 1
        - sum(pred for pred, _, _ in proved) / len(proved),
        "proved_by_true_relation": {
            relation: sum(pred for pred, _, label in proved if label == relation)
            for relation in sorted(test.relation.unique())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-e5", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs/logic.yaml").read_text(encoding="utf-8"))
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    out = ROOT / "data/logic"
    report = ROOT / "reports/logic"
    figures = report / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    formulas, pairs, qrels = build_dataset(config)
    summary = audit(formulas, pairs, qrels)
    summary["independent_solver_audit"] = independent_solver_audit(
        formulas, pairs, config["seed"]
    )
    summary["shortcut_audit"] = shortcut_audit(pairs, config["seed"])
    summary["directional_diagnostic"] = directional_diagnostic(formulas, pairs)
    for split in ("train", "dev", "test", "ood"):
        pairs[pairs.split == split].to_parquet(out / f"{split}.parquet", index=False)
    formulas.to_parquet(out / "formulas.parquet", index=False)
    qrels.to_parquet(out / "retrieval_qrels.parquet", index=False)
    write_json_lf(
        out / "manifest.json",
        {
            "seed": config["seed"],
            "generator": "synthetic_25_families_v1",
            "solver": "z3-solver 4.16.0.0",
            "config_sha256": sha256(ROOT / "configs/logic.yaml"),
            "python": platform.python_version(),
            "dependencies": {
                name: dependency_version(name)
                for name in (
                    "z3-solver",
                    "cvc5",
                    "pyarrow",
                    "pandas",
                    "numpy",
                    "scikit-learn",
                    "matplotlib",
                    "torch",
                    "transformers",
                )
            },
            "source_sha256": {
                path.relative_to(ROOT).as_posix(): sha256(path)
                for path in [
                    ROOT / "scripts/run_logic_feasibility.py",
                    *sorted((ROOT / "src/logic").glob("*.py")),
                ]
            },
            "files": {p.name: sha256(p) for p in sorted(out.glob("*.parquet"))},
            "summary": summary,
        },
    )
    print(json.dumps(summary, indent=2))
    run_baselines(config, formulas, qrels, report, figures, args.skip_e5)
    write_json_lf(
        report / "results_manifest.json",
        {
            "dataset_manifest_sha256": sha256(out / "manifest.json"),
            "e5_revision": config["e5_revision"],
            "artifacts": {
                path.relative_to(report).as_posix(): sha256(path)
                for path in [
                    report / "baseline_results.csv",
                    report / "per_query.csv",
                    *sorted(figures.glob("*.png")),
                ]
            },
        },
    )


def run_baselines(
    config: dict,
    formulas: pd.DataFrame,
    qrels: pd.DataFrame,
    report: Path,
    figures: Path,
    skip_e5: bool,
) -> None:
    test = formulas[formulas.split == "test"].sort_values("formula_id")
    lookup = {row.formula_id: Formula(row.text, row.logic) for row in test.itertuples()}
    ids = list(lookup)
    texts = {row.formula_id: row.text for row in test.itertuples()}
    documents = [Document(doc_id, texts[doc_id]) for doc_id in ids]
    relevants = defaultdict(lambda: {"forward": set(), "equivalent": set()})
    for row in qrels.itertuples():
        if row.relevant_forward:
            relevants[row.query_id]["forward"].add(row.doc_id)
        if row.relevant_equivalent:
            relevants[row.query_id]["equivalent"].add(row.doc_id)
    queries = [doc_id for doc_id in ids if relevants[doc_id]["forward"]]
    models = {
        "random": None,
        "bm25": BM25Retriever(),
        "tfidf_word": TfidfWordRetriever(),
        "ast_similarity": None,
        "symbolic_bounds": None,
        "smt_full": None,
        "symbolic_prefilter_smt": None,
    }
    if not skip_e5:
        snapshot = (
            ROOT
            / "data/model_cache/hub/models--intfloat--multilingual-e5-small/snapshots"
            / config["e5_revision"]
        )
        if (snapshot / "config.json").exists():
            from src.models.encoder import EncoderSpec
            from src.retrieval.dense import DenseRetriever

            models["frozen_e5"] = DenseRetriever(
                EncoderSpec(
                    "intfloat/multilingual-e5-small",
                    config["e5_revision"],
                    "e5",
                    512,
                    16,
                ),
                ROOT / "data/model_cache/hub",
                ROOT / "data/embeddings",
                backend="numpy",
            )
    rows = []
    per_query_rows = []
    for name, model in models.items():
        verifier = Verifier(config["solver_timeout_ms"])
        monitor = PeakRSS()
        monitor.__enter__()
        start = perf_counter()
        compiled = (
            {doc_id: compile_formula(formula) for doc_id, formula in lookup.items()}
            if name in {"ast_similarity", "symbolic_bounds", "symbolic_prefilter_smt"}
            else {}
        )
        if model is not None:
            model.fit(documents)
        build_ms = (perf_counter() - start) * 1000
        timings = []
        metrics = defaultdict(list)
        for query_id in queries:
            start = perf_counter()
            options = [doc_id for doc_id in ids if doc_id != query_id]
            if name == "random":
                rng = random.Random(f"{config['seed']}:{query_id}")
                rng.shuffle(options)
            elif name == "ast_similarity":
                options.sort(
                    key=lambda doc_id: (
                        -compiled_ast_similarity(compiled[query_id], compiled[doc_id]),
                        doc_id,
                    )
                )
            elif name in {"symbolic_bounds", "symbolic_prefilter_smt"}:
                options.sort(
                    key=lambda doc_id: (
                        -int(compiled_implies(compiled[query_id], compiled[doc_id])),
                        -compiled_ast_similarity(compiled[query_id], compiled[doc_id]),
                        doc_id,
                    )
                )
            elif name == "smt_full":
                options.sort()
            else:
                options = [
                    hit.doc_id
                    for hit in model.search(texts[query_id], len(ids))
                    if hit.doc_id != query_id
                ]
            scan_options = options.copy()
            if name in {"smt_full", "symbolic_prefilter_smt"}:
                verified = {}
                for doc_id in options:
                    if lookup[query_id].logic != lookup[doc_id].logic:
                        verified[doc_id] = False
                    elif name == "symbolic_prefilter_smt" and compiled_implies(
                        compiled[query_id], compiled[doc_id]
                    ):
                        verified[doc_id] = True
                    else:
                        verified[doc_id] = (
                            verifier.implies(lookup[query_id], lookup[doc_id]).status
                            == "unsat"
                        )
                options.sort(key=lambda doc_id: (-int(verified[doc_id]), doc_id))
            timings.append((perf_counter() - start) * 1000)
            per_query_rows.append(
                {
                    "method": name,
                    "query_id": query_id,
                    "query_text": texts[query_id],
                    "relevant_forward": len(relevants[query_id]["forward"]),
                    "forward_found_at_10": len(
                        set(options[:10]) & relevants[query_id]["forward"]
                    ),
                    "top10_ids": json.dumps(options[:10]),
                    "latency_ms": timings[-1],
                }
            )
            for target in ("forward", "equivalent"):
                gold = relevants[query_id][target]
                if not gold:
                    continue
                for k in (1, 5, 10, 100):
                    found = len(set(options[:k]) & gold)
                    metrics[f"{target}_recall@{k}"].append(found / len(gold))
                    metrics[f"{target}_precision@{k}"].append(
                        found / min(k, len(options))
                    )
                first = next(
                    (
                        rank
                        for rank, doc_id in enumerate(options[:10], 1)
                        if doc_id in gold
                    ),
                    None,
                )
                metrics[f"{target}_mrr@10"].append(1 / first if first else 0)
            for budget in config["retrieval_budgets"]:
                checked = scan_options[:budget]
                # Count verified relevance among the first B candidates. The metric
                # measures candidate ordering under a hypothetical fixed verifier budget.
                metrics[f"verified_recall@{budget}"].append(
                    len(set(checked) & relevants[query_id]["forward"])
                    / len(relevants[query_id]["forward"])
                )
        monitor.__exit__()
        row = {
            "method": name,
            "queries": len(queries),
            "documents": len(ids),
            "build_ms": build_ms,
            "embedding_cache_hit": bool(getattr(model, "cache_hit", False)),
            "model_load_ms": float(getattr(model, "model_load_seconds", 0.0)) * 1000,
            "document_encode_ms": float(getattr(model, "document_encode_seconds", 0.0))
            * 1000,
            "vector_index_build_ms": float(getattr(model, "index_build_seconds", 0.0))
            * 1000,
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
            "solver_calls": verifier.solver_calls,
            "solver_cache_hits": verifier.cache_hits,
            "verification_ms": verifier.verify_seconds * 1000,
            "peak_rss_mb": monitor.peak_bytes / 1048576,
        }
        row.update({key: float(np.mean(value)) for key, value in metrics.items()})
        rows.append(row)
        print(
            name,
            row["forward_recall@10"],
            row["p50_ms"],
            row["solver_calls"],
            flush=True,
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(report / "baseline_results.csv", index=False, lineterminator="\n")
    pd.DataFrame(per_query_rows).to_csv(
        report / "per_query.csv", index=False, lineterminator="\n"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(frame.method, frame["forward_recall@10"])
    axes[0].set_ylabel("Forward Recall@10")
    axes[1].bar(frame.method, frame.p50_ms)
    axes[1].set_yscale("symlog")
    axes[1].set_ylabel("P50 latency (ms)")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=60)
    fig.tight_layout()
    fig.savefig(figures / "baseline_quality_latency.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in frame.itertuples():
        values = [
            frame.loc[frame.method == row.method, f"verified_recall@{budget}"].iloc[0]
            for budget in config["retrieval_budgets"]
        ]
        ax.plot(config["retrieval_budgets"], values, marker="o", label=row.method)
    ax.set(
        xlabel="Candidates checked (B)",
        ylabel="Verified forward Recall",
        ylim=(0, 1.05),
    )
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "verification_budget.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
