"""Logical planning.

Turns a parsed SelectStmt into a tree of plan nodes, applying one real
optimisation on the way: **projection pushdown**. The scan is told up front
which columns the rest of the query will actually touch, so a query over two
columns of a forty-column file never materialises the other thirty-eight.

That single rule is most of why a columnar layout pays off -- without it you
would pull every column into memory and throw the extras away.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ast_nodes import (
    Aggregate,
    BinaryOp,
    ColumnRef,
    Expr,
    OrderByItem,
    SelectItem,
    SelectStmt,
    Star,
    UnaryOp,
    collect_aggregates,
)


class PlanNode:
    """Base class for logical plan nodes."""

    children: list["PlanNode"] = []

    def describe(self) -> str:
        raise NotImplementedError

    def explain(self, depth: int = 0) -> str:
        pad = "  " * depth
        lines = [f"{pad}{self.describe()}"]
        for child in self.children:
            lines.append(child.explain(depth + 1))
        return "\n".join(lines)


@dataclass
class Scan(PlanNode):
    table: str
    columns: list[str]  # pushed down; empty means "all"

    children: list[PlanNode] = field(default_factory=list, init=False)

    def describe(self) -> str:
        cols = ", ".join(self.columns) if self.columns else "*"
        return f"Scan({self.table}) [{cols}]"


@dataclass
class Filter(PlanNode):
    input: PlanNode
    predicate: Expr

    def __post_init__(self):
        self.children = [self.input]

    def describe(self) -> str:
        return f"Filter({self.predicate})"


@dataclass
class HashAggregate(PlanNode):
    input: PlanNode
    group_exprs: list[Expr]
    aggregates: list[Aggregate]
    items: list[SelectItem]
    # HAVING belongs to this node, not to a Filter above it: it runs against
    # grouped rows while the aggregate columns still exist, which is before
    # the SELECT list renames them.
    having: Expr | None = None

    def __post_init__(self):
        self.children = [self.input]

    def describe(self) -> str:
        groups = ", ".join(str(g) for g in self.group_exprs) or "-"
        aggs = ", ".join(str(a) for a in self.aggregates) or "-"
        tail = f", having={self.having}" if self.having is not None else ""
        return f"HashAggregate(groups=[{groups}], aggs=[{aggs}]{tail})"


@dataclass
class Project(PlanNode):
    input: PlanNode
    items: list[SelectItem]

    def __post_init__(self):
        self.children = [self.input]

    def describe(self) -> str:
        return "Project(" + ", ".join(str(i) for i in self.items) + ")"


@dataclass
class Sort(PlanNode):
    input: PlanNode
    order_by: list[OrderByItem]

    def __post_init__(self):
        self.children = [self.input]

    def describe(self) -> str:
        return "Sort(" + ", ".join(str(o) for o in self.order_by) + ")"


@dataclass
class Limit(PlanNode):
    input: PlanNode
    count: int
    offset: int = 0

    def __post_init__(self):
        self.children = [self.input]

    def describe(self) -> str:
        tail = f", offset={self.offset}" if self.offset else ""
        return f"Limit({self.count}{tail})"


def referenced_columns(expr: Expr, out: set[str] | None = None) -> set[str]:
    """Every column name appearing anywhere in an expression."""
    out = set() if out is None else out
    if isinstance(expr, ColumnRef):
        out.add(expr.name)
    elif isinstance(expr, BinaryOp):
        referenced_columns(expr.left, out)
        referenced_columns(expr.right, out)
    elif isinstance(expr, UnaryOp):
        referenced_columns(expr.operand, out)
    elif isinstance(expr, Aggregate):
        referenced_columns(expr.arg, out)
    return out


def plan(stmt: SelectStmt, available: list[str]) -> PlanNode:
    """Build a logical plan for `stmt` against a table with `available` columns."""
    selects_star = any(isinstance(i.expr, Star) for i in stmt.items)

    # Names the SELECT list will emit. ORDER BY runs *after* projection, so a
    # reference to one of these is an output column, not a base-table one --
    # that is what makes `ORDER BY total` work for `SUM(x) AS total`.
    output_names = {i.output_name for i in stmt.items if not isinstance(i.expr, Star)}
    if selects_star:
        output_names |= set(available)

    # -- work out the minimum set of columns this query needs.
    needed: set[str] = set()
    for item in stmt.items:
        needed |= referenced_columns(item.expr)
    if stmt.where is not None:
        needed |= referenced_columns(stmt.where)
    if stmt.having is not None:
        needed |= referenced_columns(stmt.having)
    for g in stmt.group_by:
        needed |= referenced_columns(g)

    for o in stmt.order_by:
        refs = referenced_columns(o.expr)
        # Anything already produced by the SELECT list is resolved post-Sort.
        unresolved = refs - output_names
        if unresolved:
            missing = sorted(unresolved)[0]
            if missing in available:
                raise KeyError(
                    f"ORDER BY {missing!r} requires {missing!r} in the SELECT list "
                    f"(sorting happens after projection)"
                )
            raise KeyError(f"no such column: {missing!r} (have {available})")

    if selects_star:
        pushed: list[str] = []  # cannot narrow a star
    else:
        unknown = needed - set(available)
        if unknown:
            raise KeyError(
                f"no such column: {sorted(unknown)[0]!r} (have {available})"
            )
        # Preserve the table's own column order for stable output.
        pushed = [c for c in available if c in needed]

    node: PlanNode = Scan(stmt.from_table, pushed)

    if stmt.where is not None:
        node = Filter(node, stmt.where)

    if stmt.has_aggregates:
        # Deduplicate by printed form so `SUM(x)` appearing in both the SELECT
        # list and HAVING is computed, and reported, exactly once.
        aggs: list[Aggregate] = []
        seen: set[str] = set()
        for source_expr in [i.expr for i in stmt.items] + (
            [stmt.having] if stmt.having is not None else []
        ):
            for agg in collect_aggregates(source_expr):
                if str(agg) not in seen:
                    seen.add(str(agg))
                    aggs.append(agg)
        node = HashAggregate(
            node, list(stmt.group_by), aggs, stmt.items, having=stmt.having
        )
    else:
        node = Project(node, stmt.items)

    if stmt.order_by:
        node = Sort(node, stmt.order_by)

    if stmt.limit is not None:
        node = Limit(node, stmt.limit, stmt.offset or 0)

    return node
