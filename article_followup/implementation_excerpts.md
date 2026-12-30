# Реальные фрагменты реализации v1.0.1

Фрагменты ниже автоматически скопированы из проверенного release commit. Полные вызовы и фактические списки токенов находятся в `tokenizer_examples.json`. Исходные манифесты не изменены.

## Обычный BM25

[src/retrieval/bm25.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/retrieval/bm25.py#L30-L35) · v1.0.1 · строки 30–35 · SHA-256 `4e1ec4ba5a7332e6fe680b20e82f4b94bd1ffadc0b503eceadd5e04d89556efa`

```python

    def tokenize(self, text: str) -> list[str]:
        return WORD_RE.findall(text.casefold())

    def fit(self, corpus: Sequence[Document]) -> "BM25Retriever":
        if not corpus:
```

## Настройка Math BM25

[src/retrieval/bm25.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/retrieval/bm25.py#L79-L93) · v1.0.1 · строки 79–93 · SHA-256 `4e1ec4ba5a7332e6fe680b20e82f4b94bd1ffadc0b503eceadd5e04d89556efa`

```python
class MathAwareBM25Retriever(BM25Retriever):
    def __init__(
        self,
        k1: float = 1.2,
        b: float = 0.75,
        normalize_notation: bool = True,
        canonicalize_variables: bool = False,
    ):
        super().__init__(k1, b)
        self.normalize_notation = normalize_notation
        self.canonicalize_variables = canonicalize_variables
        self.math_tokenizer = MathTokenizer(normalize_notation, canonicalize_variables)

    def tokenize(self, text: str) -> list[str]:
        return self.math_tokenizer(text)
```

## Выбор режимов в финальном запуске

[src/evaluation/final_runner.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/evaluation/final_runner.py#L231-L246) · v1.0.1 · строки 231–246 · SHA-256 `a4866f110699dca9252c3c48ded85ee57a015755aae286718526b0ee1a418cef`

```python
def _sparse_model(name: str, config: dict):
    settings = config["retrieval"]
    if name == "tfidf_word":
        return TfidfWordRetriever(tuple(settings["word_ngram_range"]))
    if name == "bm25":
        return BM25Retriever(settings["bm25_k1"], settings["bm25_b"])
    if name.startswith("math_bm25"):
        return MathAwareBM25Retriever(
            settings["bm25_k1"],
            settings["bm25_b"],
            normalize_notation=name != "math_bm25_raw",
            canonicalize_variables=name == "math_bm25_variables",
        )
    if name == "symbolic":
        return SymbolicRetriever(settings["symbolic_candidate_limit"])
    raise ValueError(name)
```

## Математический лексер и алиасы

[src/preprocessing/math_tokenizer.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/preprocessing/math_tokenizer.py#L9-L29) · v1.0.1 · строки 9–29 · SHA-256 `00d5e6e69e6201037931bbda23c609452c79dc0128111348da364a220568832e`

```python
MATH_LEX = re.compile(
    r"\\[A-Za-z]+|<=|>=|!=|==|\d+(?:\.\d+)?|[A-Za-zα-ωΑ-Ω]+|[^\s]", re.UNICODE
)
ALIASES = {
    r"\le": "<=",
    r"\leq": "<=",
    r"\leqslant": "<=",
    "≤": "<=",
    r"\ge": ">=",
    r"\geq": ">=",
    r"\geqslant": ">=",
    "≥": ">=",
    r"\ne": "!=",
    r"\neq": "!=",
    "≠": "!=",
    r"\cdot": "*",
    r"\times": "*",
    "×": "*",
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
}
```

## Классификация математических токенов

[src/preprocessing/math_tokenizer.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/preprocessing/math_tokenizer.py#L62-L90) · v1.0.1 · строки 62–90 · SHA-256 `00d5e6e69e6201037931bbda23c609452c79dc0128111348da364a220568832e`

```python
            if raw in FORMAT_COMMANDS:
                continue
            token = ALIASES.get(raw, raw) if self.normalize_notation else raw
            if token in RELATIONS:
                result.append("M:REL:" + token)
            elif token in BRACKETS:
                result.append("M:BRACKET:" + token)
            elif token in OPERATORS:
                result.append("M:OP:" + token)
            elif token.isdigit() or re.fullmatch(r"\d+\.\d+", token):
                result.append("M:NUM:" + token)
            elif re.fullmatch(r"[A-Za-z]", token):
                if self.canonicalize_variables:
                    variables.setdefault(token, f"v{len(variables)}")
                    token = variables[token]
                result.append("M:VAR:" + token)
            elif token.startswith("\\"):
                result.append("M:CMD:" + token[1:])
            else:
                result.append("M:SYM:" + token)
        return result

    def __call__(self, text: str) -> list[str]:
        output = []
        variables: dict[str, str] = {}
        start = 0
        for match in MATH_RE.finditer(text):
            plain = text[start : match.start()]
            output.extend("W:" + word.casefold() for word in WORD_RE.findall(plain))
```

## Префиксы и pooling E5

[src/models/encoder.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/models/encoder.py#L111-L130) · v1.0.1 · строки 111–130 · SHA-256 `8c0d7cc568a5e139dffba28addf4c0e58bc3ebfdae5018c5428e861e6b361e4d`

```python
            path, local_files_only=True, use_fast=True
        )
        if self.spec.family == "qwen3":
            self.tokenizer.padding_side = "left"
        model_options = (
            {"attn_implementation": self.attention_impl} if self.attention_impl else {}
        )
        self.model = AutoModel.from_pretrained(
            path, local_files_only=True, dtype=self.dtype, **model_options
        )
        self.model.to(self.device)
        self.model.eval()

    def _format(self, text: str, role: str) -> str:
        if role not in {"query", "document"}:
            raise ValueError("role must be query or document")
        if self.spec.family == "e5":
            return ("query: " if role == "query" else "passage: ") + text
        if self.spec.family == "qwen3" and role == "query":
            return f"Instruct: {self.spec.query_instruction}\nQuery:{text}"
```

## Optimizer и scheduler E5

[src/training/trainer.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/training/trainer.py#L239-L246) · v1.0.1 · строки 239–246 · SHA-256 `42a4c61af39fbe1b339a7bc0c573dcf5c4bafd82abf22452e58131e09c2e0be7`

```python
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    updates_per_epoch = len(train_examples) // config.effective_batch_size
    total_updates = updates_per_epoch * config.epochs
    warmup = max(1, round(config.warmup_fraction * total_updates))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)
    output.mkdir(parents=True, exist_ok=True)
```

## Контрастивная функция потерь

[src/training/losses.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/training/losses.py#L10-L34) · v1.0.1 · строки 10–34 · SHA-256 `d77845691f17a86edbc062daa28e7b9aa81d2963f226aabcefa803e4e29aae52`

```python
    query: torch.Tensor, documents: torch.Tensor, temperature: float = 0.05
) -> tuple[torch.Tensor, torch.Tensor]:
    """One positive at slot 0 and exactly two verified negatives at slots 1/2.

    No cross-query documents enter the denominator, preventing unverified
    in-batch false negatives.
    """
    if (
        query.ndim != 2
        or documents.ndim != 3
        or documents.shape[0] != query.shape[0]
        or documents.shape[1] != 3
        or documents.shape[2] != query.shape[1]
    ):
        raise ValueError("Expected query [B,D] and documents [B,3,D]")
    if not 0 < temperature <= 1:
        raise ValueError("temperature must be in (0, 1]")
    if query.shape[0] == 0:
        raise ValueError("Empty contrastive batch")
    query = F.normalize(query.float(), p=2, dim=-1)
    documents = F.normalize(documents.float(), p=2, dim=-1)
    cosine = torch.einsum("bd,bkd->bk", query, documents)
    targets = torch.zeros(query.shape[0], dtype=torch.long, device=query.device)
    loss = F.cross_entropy(cosine / temperature, targets)
    return loss, cosine
```

## FAISS exact flat index

[src/retrieval/vector_index.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/retrieval/vector_index.py#L54-L72) · v1.0.1 · строки 54–72 · SHA-256 `9e5cdb092d3baffc1ea204729384c4cfe911cbafd43b107a7490142034d1c833`

```python
        if self.requested_backend in {"auto", "faiss"}:
            try:
                import faiss
            except ImportError:
                if self.requested_backend == "faiss":
                    raise RuntimeError(
                        "FAISS is unavailable; choose backend=numpy or auto"
                    ) from None
            else:
                self._faiss = faiss.IndexFlatIP(matrix.shape[1])
                self._faiss.add(matrix)
                self.backend = "faiss"
                return self
        self.backend = "numpy"
        return self

    def scores_numpy(self, vector: np.ndarray) -> np.ndarray:
        if not self.ids:
            raise RuntimeError("Call fit before search")
```

## Tie-break RRF

[src/retrieval/fusion.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/retrieval/fusion.py#L45-L58) · v1.0.1 · строки 45–58 · SHA-256 `ac9a757f18cc50229ef2f7a31934d579b49fad8106d71d0dfb920b1156ac582e`

```python
    for doc_id, found in by_id.items():
        ranks = {name: found[name].rank if name in found else None for name in names}
        scores = {name: found[name].score if name in found else None for name in names}
        score = sum(1 / (rrf_k + hit.rank) for hit in found.values())
        candidates.append(Candidate(doc_id, scores, ranks, score, len(found)))
    candidates.sort(
        key=lambda c: (
            -c.rrf_score,
            -c.source_count,
            min(rank for rank in c.ranks.values() if rank is not None),
            tie_key(c.doc_id) if tie_key else c.doc_id,
        )
    )
    return candidates[:budget]
```

## CatBoost конфигурация

[src/ranking/catboost_ranker.py](https://github.com/AndHunter/MathRank/blob/ad18d18e606dc7fe269f344d3e1ad7022bfdb823/src/ranking/catboost_ranker.py#L13-L41) · v1.0.1 · строки 13–41 · SHA-256 `6296775ccc24a99181a3a9423055e23c36f5014c3ef3a1cd21644ea0c55b0022`

```python
class GroupRanker:
    def __init__(
        self,
        features: Sequence[str],
        *,
        loss_function: str = "YetiRank",
        iterations: int = 200,
        depth: int = 4,
        learning_rate: float = 0.05,
        seed: int = 20261226,
    ):
        if loss_function not in {"YetiRank", "PairLogit"}:
            raise ValueError("Unsupported ranking loss")
        self.features = tuple(features)
        self.model = CatBoostRanker(
            loss_function=loss_function,
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            random_seed=seed,
            verbose=False,
            thread_count=4,
            allow_writing_files=False,
        )

    def fit(
        self,
        train: pd.DataFrame,
        validation: pd.DataFrame | None = None,
```

## Что делают правила на контрольных входах

- Обычный BM25 ищет `\b\w+\b` после casefold; знаки `^`, `-`, `=`, `≤` не становятся отдельными токенами.
- Math raw выделяет математический span `$...$`, отдельно маркирует число, переменную, оператор, отношение, скобку и соседние bigrams `MB:`. В raw `\leq` остаётся командой, а `≤` — символом/отношением согласно классификации.
- Math notation применяет таблицу `ALIASES` только внутри math span: `\leq` и `≤` переходят в `<=`; `\geq` переходит в `>=`. Знак и число сохраняются, `<=` и `>=` не сливаются.
- Math variables заменяет однобуквенные ASCII-переменные на `v0`, `v1` в порядке первого появления внутри одного текста. Это не символьное доказательство эквивалентности и может стереть различие имён.
- Вне распознанного math span Unicode `≤` остаётся `M:PLAIN:≤`: таблица alias там не применяется. `\( ... \)` распознаётся, а незакрытый `$` не образует математический span. Проверить случаи `unicode_leq_plain`, `latex_parenthesized` и `unclosed_math_span` в JSON.
- Запись `x^2-5x+6=0` не превращается автоматически в полностью разобранное выражение: лексер сохраняет последовательность токенов и биграмм, а не строит AST. Соседство `5x` зависит от фактического разбиения `MATH_LEX`.
