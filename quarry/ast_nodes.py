"""Abstract syntax tree produced by the parser.

Kept separate from the parser so that the planner can import the node types
without dragging in parsing machinery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

AGGREGATE_NAMES = frozenset({"count", "sum", "avg", "min", "max"})


class Expr:
    """Base class for every expression node."""


@dataclass(frozen=True)
class Star(Expr):
    """The `*` in `SELECT *` or `COUNT(*)`."""

    def __str__(self) -> str:
        return "*"


@dataclass(frozen=True)
class ColumnRef(Expr):
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Literal(Expr):
    value: Any

    def __str__(self) -> str:
        if isinstance(self.value, str):
            return f"'{self.value}'"
        return str(self.value)


@dataclass(frozen=True)
class BinaryOp(Expr):
    op: str
    left: Expr
    right: Expr

    def __str__(self) -> str:
        return f"({self.left} {self.op} {self.right})"


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str
    operand: Expr

    def __str__(self) -> str:
        return f"({self.op} {self.operand})"


@dataclass(frozen=True)
class Aggregate(Expr):
    """COUNT / SUM / AVG / MIN / MAX over one argument."""

    func: str
    arg: Expr

    def __str__(self) -> str:
        return f"{self.func.upper()}({self.arg})"


@dataclass(frozen=True)
class SelectItem:
    expr: Expr
    alias: str | None = None

    @property
    def output_name(self) -> str:
        if self.alias:
            return self.alias
        if isinstance(self.expr, ColumnRef):
            return self.expr.name
        return str(self.expr)

    def __str__(self) -> str:
        return f"{self.expr} AS {self.alias}" if self.alias else str(self.expr)


@dataclass(frozen=True)
class OrderByItem:
    expr: Expr
    descending: bool = False

    def __str__(self) -> str:
        return f"{self.expr} {'DESC' if self.descending else 'ASC'}"


@dataclass
class SelectStmt:
    items: list[SelectItem]
    from_table: str
    where: Expr | None = None
    group_by: list[Expr] = field(default_factory=list)
    having: Expr | None = None
    order_by: list[OrderByItem] = field(default_factory=list)
    limit: int | None = None
    offset: int | None = None

    @property
    def has_aggregates(self) -> bool:
        return bool(self.group_by) or any(
            _contains_aggregate(item.expr) for item in self.items
        )

    def __str__(self) -> str:
        parts = ["SELECT " + ", ".join(str(i) for i in self.items)]
        parts.append(f"FROM {self.from_table}")
        if self.where:
            parts.append(f"WHERE {self.where}")
        if self.group_by:
            parts.append("GROUP BY " + ", ".join(str(g) for g in self.group_by))
        if self.having:
            parts.append(f"HAVING {self.having}")
        if self.order_by:
            parts.append("ORDER BY " + ", ".join(str(o) for o in self.order_by))
        if self.limit is not None:
            parts.append(f"LIMIT {self.limit}")
        return " ".join(parts)


def _contains_aggregate(expr: Expr) -> bool:
    if isinstance(expr, Aggregate):
        return True
    if isinstance(expr, BinaryOp):
        return _contains_aggregate(expr.left) or _contains_aggregate(expr.right)
    if isinstance(expr, UnaryOp):
        return _contains_aggregate(expr.operand)
    return False


def collect_aggregates(expr: Expr, out: list[Aggregate] | None = None) -> list[Aggregate]:
    """Every Aggregate node inside `expr`, in left-to-right order."""
    out = [] if out is None else out
    if isinstance(expr, Aggregate):
        out.append(expr)
    elif isinstance(expr, BinaryOp):
        collect_aggregates(expr.left, out)
        collect_aggregates(expr.right, out)
    elif isinstance(expr, UnaryOp):
        collect_aggregates(expr.operand, out)
    return out
