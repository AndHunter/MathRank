import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.evaluation.benchmark import load_verified_dev
from src.preprocessing.dense_dev import build_dense_dev
from src.retrieval.base import Document
from src.retrieval.vector_index import VectorIndex, l2_normalize


def test_full_top_k_handles_zeros_negatives_and_ties(tmp_path):
    ids = ["z", "a", "b", "m"]
    vectors = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    query = np.array([1, 0], dtype=np.float32)
    numpy_index = VectorIndex("numpy").fit(ids, vectors)
    expected = ["a", "z", "b", "m"]
    assert [hit.doc_id for hit in numpy_index.search(query, 100)] == expected
    assert [hit.rank for hit in numpy_index.search(query, 100)] == [1, 2, 3, 4]
    assert [hit.doc_id for hit in numpy_index.search(query, 2)] == expected[:2]
    path = tmp_path / "vectors.npz"
    numpy_index.save(path)
    assert VectorIndex.load(path, "numpy").search(query, 4) == numpy_index.search(
        query, 4
    )


def test_faiss_matches_numpy_exact_search():
    pytest.importorskip("faiss")
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(121, 17)).astype(np.float32)
    ids = [f"d{i:03d}" for i in range(len(vectors))]
    query = rng.normal(size=17).astype(np.float32)
    faiss_index = VectorIndex("faiss").fit(ids, vectors)
    numpy_index = VectorIndex("numpy").fit(ids, vectors)
    assert [hit.doc_id for hit in faiss_index.search(query, 100)] == [
        hit.doc_id for hit in numpy_index.search(query, 100)
    ]
    assert (
        np.max(
            np.abs(faiss_index.scores_numpy(query) - numpy_index.scores_numpy(query))
        )
        < 1e-6
    )
    tied = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    tied_ids = ["z", "a", "b", "m"]
    assert [
        hit.doc_id
        for hit in VectorIndex("faiss")
        .fit(tied_ids, tied)
        .search(np.array([1, 0]), 100)
    ] == ["a", "z", "b", "m"]
    batch = np.stack([query, -query, query])
    assert [
        [hit.doc_id for hit in row] for row in faiss_index.search_many(batch, 20, 2)
    ] == [[hit.doc_id for hit in numpy_index.search(row, 20)] for row in batch]
    tied_index = VectorIndex("faiss").fit(tied_ids, tied)
    assert [hit.doc_id for hit in tied_index.search_many(np.array([[1, 0]]), 1)[0]] == [
        "a"
    ]


def test_invalid_vectors_rejected():
    with pytest.raises(ValueError):
        l2_normalize(np.array([[0, 0]], dtype=np.float32))
    with pytest.raises(ValueError):
        VectorIndex("numpy").fit(["a", "a"], np.array([[1, 0], [0, 1]]))


def test_encoder_pooling_and_math_notation_without_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.encoder import EncoderSpec, FrozenEncoder, normalize_math_text

    base = dict(
        model_id="intfloat/multilingual-e5-small",
        revision="a" * 40,
        max_length=512,
        batch_size=2,
        device="cpu",
    )
    e5 = FrozenEncoder(EncoderSpec(family="e5", **base), tmp_path)
    hidden = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [99.0, 0.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.allclose(e5._pool(hidden, mask), torch.tensor([[2.0, 0.0]]))
    bge = FrozenEncoder(EncoderSpec(family="bge_m3", **base), tmp_path)
    assert torch.equal(bge._pool(hidden, mask), hidden[:, 0])
    qwen = FrozenEncoder(
        EncoderSpec(family="qwen3", query_instruction="Find matching tasks.", **base),
        tmp_path,
    )
    assert qwen._format("x+1=2", "query").startswith(
        "Instruct: Find matching tasks.\nQuery:"
    )
    assert normalize_math_text(r"Solve $x\leq 2$, $y\ne 0$") == "Solve $x<= 2$, $y!= 0$"
    assert normalize_math_text(r"$x\leq 2$") != normalize_math_text(r"$x\geq 2$")


def test_embedding_cache_key_depends_on_revision_and_corpus(tmp_path):
    pytest.importorskip("torch")
    from src.models.encoder import EncoderSpec
    from src.retrieval.dense import DenseRetriever, corpus_sha256

    one = EncoderSpec(
        "intfloat/multilingual-e5-small", "a" * 40, "e5", 512, 2, device="cpu"
    )
    two = EncoderSpec(
        "intfloat/multilingual-e5-small", "b" * 40, "e5", 512, 2, device="cpu"
    )
    documents = [Document("d1", "Solve $x=1$.")]
    other = [Document("d1", "Solve $x=2$.")]
    assert corpus_sha256(documents) != corpus_sha256(other)
    a = DenseRetriever(one, tmp_path, tmp_path)
    b = DenseRetriever(two, tmp_path, tmp_path)
    a.corpus_hash = b.corpus_hash = corpus_sha256(documents)
    assert a._cache_key() != b._cache_key()


def test_supplemental_qrels_and_unjudged_corpus_are_separate(tmp_path):
    source = tmp_path / "independent_dev.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": f"source{i}",
                    "clean_text": f"Independent problem {i}",
                    "group_id": f"group{i}",
                }
                for i in range(4)
            ]
        ),
        source,
    )
    manifest = build_dense_dev(tmp_path, source, per_kind=2, distractors=4)
    documents, queries, qrels = load_verified_dev(tmp_path)
    expanded = pq.read_table(tmp_path / "expanded_corpus_unjudged.parquet").to_pylist()
    assert len(queries) == 8 and len(documents) == 24 and len(qrels) == 8
    assert len({row["family_id"] for row in queries}) == 8
    assert len(expanded) == 28
    assert sum(row["label_status"] == "unjudged" for row in expanded) == 4
    assert manifest["expanded_corpus_qrels_complete"] is False
