"""Type system for the Quarry columnar engine.

Quarry stores every column as a contiguous typed array. The set of types is
deliberately small -- the interesting engineering is in execution, not in
having a rich type lattice.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class DType(Enum):
    """A physical column type.

    Each maps onto exactly one NumPy dtype so that operators can stay
    vectorised without per-value dispatch.
    """

    INT64 = "int64"
    FLOAT64 = "float64"
    BOOL = "bool"
    STRING = "string"

    @property
    def numpy_dtype(self) -> np.dtype:
        return {
            DType.INT64: np.dtype(np.int64),
            DType.FLOAT64: np.dtype(np.float64),
            DType.BOOL: np.dtype(np.bool_),
            DType.STRING: np.dtype(object),
        }[self]

    @property
    def is_numeric(self) -> bool:
        return self in (DType.INT64, DType.FLOAT64)

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Field:
    """One named column in a schema."""

    name: str
    dtype: DType

    def __str__(self) -> str:
        return f"{self.name}: {self.dtype}"


@dataclass(frozen=True)
class Schema:
    """An ordered collection of fields."""

    fields: tuple[Field, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    def index_of(self, name: str) -> int:
        for i, f in enumerate(self.fields):
            if f.name == name:
                return i
        raise KeyError(f"no such column: {name!r} (have {list(self.names)})")

    def field(self, name: str) -> Field:
        return self.fields[self.index_of(name)]

    def has(self, name: str) -> bool:
        return any(f.name == name for f in self.fields)

    def __len__(self) -> int:
        return len(self.fields)

    def __iter__(self):
        return iter(self.fields)

    def __str__(self) -> str:
        return ", ".join(str(f) for f in self.fields)


def promote(left: DType, right: DType) -> DType:
    """Result type of an arithmetic op between two numeric types."""
    if not (left.is_numeric and right.is_numeric):
        raise TypeError(f"arithmetic requires numeric operands, got {left} and {right}")
    if left is DType.FLOAT64 or right is DType.FLOAT64:
        return DType.FLOAT64
    return DType.INT64


def infer_dtype(samples: list[str]) -> DType:
    """Guess a column type from raw CSV text values.

    Tried in order int -> float -> bool -> string, so the narrowest type that
    fits every sample wins. Empty strings are treated as missing and force a
    numeric column up to FLOAT64 so that NaN can represent the gap.
    """
    non_empty = [s for s in samples if s != ""]
    if not non_empty:
        return DType.STRING

    has_empty = len(non_empty) < len(samples)

    if all(_is_int(s) for s in non_empty):
        # An int column with holes has to widen: NaN only exists in float space.
        return DType.FLOAT64 if has_empty else DType.INT64

    if all(_is_float(s) for s in non_empty):
        return DType.FLOAT64

    if all(s.lower() in ("true", "false") for s in non_empty):
        return DType.BOOL

    return DType.STRING


def _is_int(s: str) -> bool:
    body = s[1:] if s[:1] in "+-" else s
    return body.isdigit()


def _is_float(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True
