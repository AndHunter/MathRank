"""Versioned index building and verified loading from trusted local artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version as package_version
from pathlib import Path

import joblib

from src.retrieval.base import Document
from src.retrieval.bm25 import BM25Retriever, MathAwareBM25Retriever
from src.retrieval.symbolic import SymbolicRetriever

from .config import PUBLIC_METHODS, ROOT, Settings, canonical_hash

FORMAT_VERSION = 1
INDEX_FILES = {
    "math_bm25": "index.joblib",
    "symbolic": "index.joblib",
    "bm25_aux": "index.joblib",
    "e5": "index.npz",
    "e5_c": "index.npz",
    "hybrid": "features.joblib",
}
CODE_FILES = {
    "math_bm25": (
        "src/retrieval/base.py",
        "src/retrieval/bm25.py",
        "src/preprocessing/math_tokenizer.py",
        "src/preprocessing/text.py",
    ),
    "symbolic": (
        "src/retrieval/base.py",
        "src/retrieval/symbolic.py",
        "src/preprocessing/math_parser.py",
        "src/preprocessing/text.py",
        "src/features/equivalence.py",
        "src/features/symbolic.py",
        "src/features/math_ast.py",
    ),
    "bm25_aux": ("src/retrieval/base.py", "src/retrieval/bm25.py"),
    "e5": (
        "src/retrieval/base.py",
        "src/retrieval/dense.py",
        "src/retrieval/vector_index.py",
        "src/models/encoder.py",
        "src/preprocessing/text.py",
        "src/preprocessing/math_tokenizer.py",
    ),
    "e5_c": (
        "src/retrieval/base.py",
        "src/retrieval/dense.py",
        "src/retrieval/vector_index.py",
        "src/models/encoder.py",
        "src/preprocessing/text.py",
        "src/preprocessing/math_tokenizer.py",
    ),
    "hybrid": (
        "src/retrieval/hybrid.py",
        "src/retrieval/fusion.py",
        "src/features/ranking_features.py",
        "src/ranking/symbolic_confidence.py",
        "src/features/equivalence.py",
        "src/features/math_ast.py",
        "src/features/symbolic.py",
        "src/preprocessing/math_parser.py",
        "src/preprocessing/text.py",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_corpus(
    settings: Settings,
) -> tuple[list[Document], dict[str, dict[str, str]], str]:
    path = settings.corpus_path
    digest = sha256_file(path)
    docs: list[Document] = []
    metadata: dict[str, dict[str, str]] = {}
    limit = settings.values["corpus"]["max_document_chars"]
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row) != {"id", "text", "source", "license"}:
                raise ValueError(
                    f"Invalid corpus row {line_number}: expected id,text,source,license"
                )
            if not all(isinstance(row[key], str) and row[key].strip() for key in row):
                raise ValueError(f"Empty corpus field at row {line_number}")
            if len(row["text"]) > limit:
                raise ValueError(f"Document too long at row {line_number}")
            if row["id"] in metadata:
                raise ValueError(f"Duplicate document ID: {row['id']}")
            if "::eq::" in row["id"] or "::nm::" in row["id"]:
                raise ValueError(
                    "Official benchmark-style IDs are forbidden in demo corpus"
                )
            docs.append(Document(row["id"], row["text"]))
            metadata[row["id"]] = {"source": row["source"], "license": row["license"]}
    if not docs:
        raise ValueError("Demo corpus is empty")
    return docs, metadata, digest


def _snapshot_path(settings: Settings, *, fine_tuned: bool) -> Path:
    e5 = settings.values["methods"]["e5"]
    if fine_tuned:
        return settings.path(settings.values["methods"]["hybrid"]["e5_c_export"])
    return (
        settings.path(e5["model_cache"])
        / ("models--" + e5["model_id"].replace("/", "--"))
        / "snapshots"
        / e5["revision"]
    )


def _model_fingerprint(settings: Settings, *, fine_tuned: bool) -> dict:
    path = _snapshot_path(settings, fine_tuned=fine_tuned)
    weights = next(
        (
            path / name
            for name in ("model.safetensors", "pytorch_model.bin")
            if (path / name).is_file()
        ),
        None,
    )
    if not (path / "config.json").is_file() or weights is None:
        raise FileNotFoundError("Pinned E5 snapshot is unavailable locally")
    actual = sha256_file(weights)
    expected = (
        settings.values["methods"]["hybrid"]["e5_c_weights_sha256"]
        if fine_tuned
        else settings.values["methods"]["e5"]["weights_sha256"]
    )
    if actual != expected:
        raise ValueError("Pinned E5 checkpoint hash mismatch")
    return {
        "revision": settings.values["methods"]["e5"]["revision"],
        "weights_sha256": actual,
        "config_sha256": sha256_file(path / "config.json"),
    }


def index_spec(settings: Settings, method: str, corpus_sha256: str) -> dict:
    if method not in INDEX_FILES:
        raise ValueError(f"Unknown index method: {method}")
    config = settings.values["methods"]
    parameters = (
        config[method]
        if method in {"math_bm25", "symbolic", "e5", "hybrid"}
        else {"k1": config["math_bm25"]["k1"], "b": config["math_bm25"]["b"]}
        if method == "bm25_aux"
        else config["e5"]
    )
    parameters = {key: value for key, value in parameters.items() if key != "enabled"}
    code = {
        name: sha256_file(ROOT / name)
        for name in (
            *CODE_FILES[method],
            "src/serving/indexing.py",
            "src/serving/config.py",
        )
    }
    package_names = ("numpy", "scikit-learn", "scipy", "sympy", "joblib")
    dependencies = {name: package_version(name) for name in package_names}
    spec = {
        "format_version": FORMAT_VERSION,
        "method": method,
        "corpus_sha256": corpus_sha256,
        "parameters": parameters,
        "code_sha256": code,
        "dependencies": dependencies,
        "python_hash_seed": (
            os.environ["PYTHONHASHSEED"]
            if os.environ.get("PYTHONHASHSEED") not in (None, "random")
            else f"random:{hash('mathrank-index')}"
        ),
    }
    if method in {"e5", "e5_c"}:
        spec["model"] = _model_fingerprint(settings, fine_tuned=method == "e5_c")
        spec["dependencies"].update(
            {name: package_version(name) for name in ("torch", "transformers")}
        )
    if method == "hybrid":
        ranker = settings.path(config["hybrid"]["ranker_path"])
        if (
            not ranker.is_file()
            or sha256_file(ranker) != config["hybrid"]["ranker_sha256"]
        ):
            raise ValueError("Pinned CatBoost checkpoint is missing or changed")
        spec["ranker_sha256"] = sha256_file(ranker)
        spec["dependencies"]["catboost"] = package_version("catboost")
        spec["components"] = {
            name: index_version(index_spec(settings, name, corpus_sha256))
            for name in ("math_bm25", "symbolic", "e5", "e5_c", "bm25_aux")
        }
    return spec


def index_version(spec: dict) -> str:
    return canonical_hash(spec)[:20]


def index_folder(settings: Settings, method: str, corpus_sha256: str) -> Path:
    return (
        settings.index_root
        / method
        / index_version(index_spec(settings, method, corpus_sha256))
    )


@dataclass(frozen=True)
class LoadedIndex:
    model: object
    manifest: dict
    load_seconds: float


def _new_model(settings: Settings, method: str):
    config = settings.values["methods"]
    if method == "math_bm25":
        values = config[method]
        return MathAwareBM25Retriever(
            values["k1"],
            values["b"],
            values["normalize_notation"],
            values["canonicalize_variables"],
        )
    if method == "symbolic":
        return SymbolicRetriever(config[method]["candidate_limit"])
    if method == "bm25_aux":
        return BM25Retriever(config["math_bm25"]["k1"], config["math_bm25"]["b"])
    if method in {"e5", "e5_c"}:
        from src.models.encoder import EncoderSpec
        from src.retrieval.dense import DenseRetriever

        values = config["e5"]
        local = _snapshot_path(settings, fine_tuned=True) if method == "e5_c" else None
        spec = EncoderSpec(
            model_id=values["model_id"],
            revision=values["revision"],
            family="e5",
            max_length=values["max_length"],
            batch_size=values["batch_size"],
            device=values["device"],
            local_path=str(local) if local else "",
            artifact_sha256=config["hybrid"]["e5_c_weights_sha256"] if local else "",
        )
        return DenseRetriever(
            spec,
            settings.path(values["model_cache"]),
            settings.path(values["embedding_cache"]),
            backend="numpy",
        )
    raise ValueError(f"Unsupported model: {method}")


def build_index(
    settings: Settings, method: str, *, allow_disabled: bool = False
) -> dict:
    if method not in INDEX_FILES:
        raise ValueError(f"Unknown method: {method}")
    if (
        method in PUBLIC_METHODS
        and not allow_disabled
        and not settings.values["methods"][method]["enabled"]
    ):
        raise ValueError(f"Method is disabled: {method}")
    docs, _, corpus_sha = load_corpus(settings)
    if method == "hybrid":
        for dependency in ("math_bm25", "symbolic", "e5", "e5_c", "bm25_aux"):
            build_index(settings, dependency, allow_disabled=True)
    spec = index_spec(settings, method, corpus_sha)
    version_id = index_version(spec)
    destination = settings.index_root / method / version_id
    if destination.exists():
        return load_index(settings, method, docs, corpus_sha).manifest
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=destination.parent) as temp:
        staging = Path(temp)
        started = time.perf_counter()
        if method == "hybrid":
            from src.features.ranking_features import RankingFeatureExtractor

            artifact = RankingFeatureExtractor(docs, lazy_math=False)
            joblib.dump(artifact, staging / INDEX_FILES[method], compress=3)
        else:
            model = _new_model(settings, method)
            model.fit(docs)
            model.save(staging / INDEX_FILES[method])
        build_seconds = time.perf_counter() - started
        files = {INDEX_FILES[method]: sha256_file(staging / INDEX_FILES[method])}
        manifest = {
            "version": version_id,
            "spec": spec,
            "files_sha256": files,
            "documents": len(docs),
            "build_seconds": build_seconds,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            staging.rename(destination)
        except FileExistsError:
            # A concurrent builder won; verify and reuse its complete output.
            return load_index(settings, method, docs, corpus_sha).manifest
    return manifest


def load_index(
    settings: Settings, method: str, docs: list[Document], corpus_sha256: str
) -> LoadedIndex:
    spec = index_spec(settings, method, corpus_sha256)
    folder = settings.index_root / method / index_version(spec)
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Compatible index unavailable: {method}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("spec") != spec
        or manifest.get("version") != index_version(spec)
        or manifest.get("documents") != len(docs)
    ):
        raise ValueError(f"Index compatibility check failed: {method}")
    expected_file = INDEX_FILES[method]
    if set(manifest.get("files_sha256", {})) != {expected_file}:
        raise ValueError(f"Index file manifest invalid: {method}")
    artifact = folder / expected_file
    if (
        not artifact.is_file()
        or sha256_file(artifact) != manifest["files_sha256"][expected_file]
    ):
        raise ValueError(f"Index checksum mismatch: {method}")
    started = time.perf_counter()
    if method == "hybrid":
        model = joblib.load(artifact)
        from src.features.ranking_features import RankingFeatureExtractor

        if not isinstance(model, RankingFeatureExtractor) or [
            d.doc_id for d in model.docs
        ] != [d.doc_id for d in docs]:
            raise ValueError("Hybrid feature index does not match corpus")
    elif method in {"e5", "e5_c"}:
        from src.retrieval.dense import DenseRetriever

        model = DenseRetriever.load(artifact)
        if model.index is None or model.index.ids != [d.doc_id for d in docs]:
            raise ValueError("Dense index IDs do not match corpus")
        expected = _new_model(settings, method)
        stored_spec = asdict(model.spec)
        current_spec = asdict(expected.spec)
        stored_spec["local_path"] = current_spec["local_path"]
        if (
            stored_spec != current_spec
            or model.corpus_hash != _corpus_model_hash(docs)
            or model.backend != expected.backend
            or model.normalize_math != expected.normalize_math
        ):
            raise ValueError("Dense model/index mismatch")
        # DenseRetriever.save stores machine-local paths; bind this verified
        # artifact to the current operator configuration after relocation.
        model.spec = expected.spec
        model.model_cache = expected.model_cache
        model.embedding_cache = expected.embedding_cache
        model._encoder().load()
    else:
        expected_cls = {
            "math_bm25": MathAwareBM25Retriever,
            "symbolic": SymbolicRetriever,
            "bm25_aux": BM25Retriever,
        }[method]
        model = expected_cls.load(artifact)
        if model.ids != [d.doc_id for d in docs]:
            raise ValueError("Index IDs do not match corpus")
        expected = _new_model(settings, method)
        if method == "math_bm25" and (
            model.k1,
            model.b,
            model.normalize_notation,
            model.canonicalize_variables,
        ) != (
            expected.k1,
            expected.b,
            expected.normalize_notation,
            expected.canonicalize_variables,
        ):
            raise ValueError("Math BM25 model/index parameters mismatch")
        if method == "symbolic" and model.candidate_limit != expected.candidate_limit:
            raise ValueError("Symbolic model/index parameters mismatch")
        if method == "bm25_aux" and (model.k1, model.b) != (expected.k1, expected.b):
            raise ValueError("BM25 model/index parameters mismatch")
    return LoadedIndex(model, manifest, time.perf_counter() - started)


def _corpus_model_hash(docs: list[Document]) -> str:
    from src.retrieval.dense import corpus_sha256

    return corpus_sha256(docs)
