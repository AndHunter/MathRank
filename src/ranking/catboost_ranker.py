"""CatBoost ranker wrapper with strict query-group boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool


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
        early_stopping_rounds: int = 30,
    ) -> "GroupRanker":
        if not self.features or any(name not in train for name in self.features):
            raise ValueError("Missing ranking feature")
        if train.groupby("query_id", sort=False).ngroups < 2:
            raise ValueError("At least two independent queries required")
        if validation is not None and set(train.query_id) & set(validation.query_id):
            raise ValueError("Train and validation query overlap")

        def pool(frame: pd.DataFrame) -> Pool:
            blocks = frame.query_id.ne(frame.query_id.shift()).cumsum()
            if blocks.groupby(frame.query_id).nunique().gt(1).any():
                raise ValueError("Query rows must be contiguous")
            matrix = frame.loc[:, self.features].astype(float)
            if not np.isfinite(matrix.to_numpy()).all():
                raise ValueError("Nonfinite ranking feature")
            return Pool(
                matrix,
                label=frame.relevance.to_numpy(),
                group_id=frame.query_id.astype(str).to_numpy(),
                feature_names=list(self.features),
            )

        train_pool = pool(train)
        val_pool = pool(validation) if validation is not None else None
        self.model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=early_stopping_rounds
            if val_pool is not None
            else None,
        )
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(frame.loc[:, self.features]), dtype=float)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))

    def feature_importance(self) -> dict[str, float]:
        return dict(
            zip(
                self.features,
                map(
                    float,
                    self.model.get_feature_importance(type="PredictionValuesChange"),
                ),
            )
        )
