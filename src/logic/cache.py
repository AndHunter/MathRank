"""Bounded in-process cache for exact verifier results."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any


class VerificationCache:
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.values: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def get(self, key: tuple[Any, ...]) -> Any:
        value = self.values.get(key)
        if value is not None:
            self.values.move_to_end(key)
        return value

    def put(self, key: tuple[Any, ...], value: Any) -> None:
        self.values[key] = value
        self.values.move_to_end(key)
        if len(self.values) > self.capacity:
            self.values.popitem(last=False)
