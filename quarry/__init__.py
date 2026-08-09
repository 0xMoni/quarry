"""Quarry -- a columnar analytics query engine.

    >>> import quarry
    >>> db = quarry.Database()
    >>> db.read_csv("sales", "sales.csv")
    >>> result = db.sql("SELECT region, SUM(price) AS total FROM sales GROUP BY region")
    >>> result.to_string()
"""

from __future__ import annotations

from pathlib import Path

from .executor import ExecutionError, execute
from .lexer import LexError
from .parser import ParseError, parse
from .planner import PlanNode, plan
from .storage import Column, Table
from .types import DType, Field, Schema

__version__ = "0.1.0"

__all__ = [
    "Database",
    "Table",
    "Column",
    "Schema",
    "Field",
    "DType",
    "QuarryError",
    "ParseError",
    "LexError",
    "ExecutionError",
]


class QuarryError(Exception):
    """Base class for errors surfaced by the Database API."""


class Database:
    """A named collection of in-memory tables."""

    def __init__(self):
        self.tables: dict[str, Table] = {}

    # ---- registration -----------------------------------------------------

    def register(self, name: str, table: Table) -> Table:
        self.tables[name] = table
        return table

    def read_csv(self, name: str, path: str | Path, **kwargs) -> Table:
        """Load a CSV file and register it under `name`."""
        table = Table.from_csv(path, **kwargs)
        return self.register(name, table)

    def table(self, name: str) -> Table:
        try:
            return self.tables[name]
        except KeyError:
            known = ", ".join(sorted(self.tables)) or "none"
            raise QuarryError(
                f"no such table: {name!r} (registered: {known})"
            ) from None

    # ---- querying ---------------------------------------------------------

    def build_plan(self, sql: str) -> tuple[PlanNode, Table]:
        stmt = parse(sql)
        source = self.table(stmt.from_table)
        return plan(stmt, list(source.schema.names)), source

    def sql(self, query: str) -> Table:
        """Parse, plan and execute `query`, returning the result table."""
        node, source = self.build_plan(query)
        return execute(node, source)

    def explain(self, query: str) -> str:
        """Return the logical plan for `query` without running it."""
        node, _ = self.build_plan(query)
        return node.explain()

    def __repr__(self) -> str:
        return f"<Database tables={sorted(self.tables)}>"


def _to_string(self: Table, max_rows: int = 20) -> str:
    """Render a table as an aligned text grid."""
    names = list(self.schema.names)
    if not names:
        return "(empty result)"

    shown = min(max_rows, self.num_rows)
    body = [
        [_fmt(v) for v in row]
        for row in list(self.head(shown).rows())
    ]

    widths = [len(n) for n in names]
    for row in body:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    sep = "-+-".join("-" * w for w in widths)
    lines = [
        " | ".join(n.ljust(widths[i]) for i, n in enumerate(names)),
        sep,
    ]
    lines.extend(
        " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        for row in body
    )

    if self.num_rows > shown:
        lines.append(f"... {self.num_rows - shown} more rows")
    lines.append(f"({self.num_rows} rows)")
    return "\n".join(lines)


def _fmt(value) -> str:
    import numpy as np

    if value is None:
        return "NULL"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "NULL"
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        # 10 significant digits: enough to be faithful, few enough to hide the
        # float noise that summing 150k values leaves in the low bits
        # (47579334.360001 is really 47579334.36). Falls back to fixed notation
        # rather than letting large magnitudes render as "4.75793e+07".
        formatted = f"{value:.10g}"
        if "e" in formatted or "E" in formatted:
            formatted = f"{value:.6f}".rstrip("0").rstrip(".")
        return formatted or "0"
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    return str(value)


# Attached here rather than in storage.py so that the storage layer stays free
# of presentation concerns.
Table.to_string = _to_string  # type: ignore[attr-defined]
