"""Vectorised execution.

Every operator works a **column at a time**, not a row at a time. Evaluating
`price * quantity > 100` over a million rows is three NumPy calls over three
contiguous arrays, so the comparison runs in compiled code and the Python
interpreter is touched once per operator rather than once per row.

That is the whole performance argument against a row store: SQLite walks a
million rows through its virtual machine; Quarry walks three arrays.
"""

from __future__ import annotations

import numpy as np

from .ast_nodes import (
    Aggregate,
    BinaryOp,
    ColumnRef,
    Expr,
    Literal,
    OrderByItem,
    SelectItem,
    Star,
    UnaryOp,
)
from .planner import (
    Filter,
    HashAggregate,
    Limit,
    PlanNode,
    Project,
    Scan,
    Sort,
)
from .storage import Column, Table
from .types import DType, promote


class ExecutionError(Exception):
    """Raised when a plan cannot be executed against the given data."""


# ---------------------------------------------------------------------------
# Expression evaluation
# ---------------------------------------------------------------------------


def _dtype_of_array(arr: np.ndarray) -> DType:
    if arr.dtype == np.bool_:
        return DType.BOOL
    if np.issubdtype(arr.dtype, np.integer):
        return DType.INT64
    if np.issubdtype(arr.dtype, np.floating):
        return DType.FLOAT64
    return DType.STRING


def eval_expr(expr: Expr, table: Table) -> np.ndarray:
    """Evaluate `expr` over every row of `table`, returning one array."""
    n = table.num_rows

    if isinstance(expr, ColumnRef):
        # Decodes dictionary columns. Callers that can work on raw codes --
        # grouping and equality filters -- bypass this deliberately.
        return table.column(expr.name).values()

    if isinstance(expr, Literal):
        if expr.value is None:
            return np.full(n, np.nan, dtype=np.float64)
        if isinstance(expr.value, bool):
            return np.full(n, expr.value, dtype=np.bool_)
        if isinstance(expr.value, str):
            return np.full(n, expr.value, dtype=object)
        if isinstance(expr.value, int):
            return np.full(n, expr.value, dtype=np.int64)
        return np.full(n, expr.value, dtype=np.float64)

    if isinstance(expr, UnaryOp):
        val = eval_expr(expr.operand, table)
        if expr.op == "-":
            return -val
        if expr.op == "not":
            return ~_as_bool(val)
        raise ExecutionError(f"unsupported unary operator {expr.op!r}")

    if isinstance(expr, BinaryOp):
        return _eval_binary(expr, table)

    if isinstance(expr, Aggregate):
        raise ExecutionError(
            f"aggregate {expr} cannot appear here -- it needs a GROUP BY context"
        )

    if isinstance(expr, Star):
        raise ExecutionError("'*' is not a value expression")

    raise ExecutionError(f"cannot evaluate expression node {type(expr).__name__}")


def _dict_equality_fast_path(expr: BinaryOp, table: Table) -> np.ndarray | None:
    """Compare a dictionary column to a string literal without decoding it.

    `region = 'north'` becomes one int32 comparison over the code array rather
    than a million Python string comparisons. Returns None when the shape does
    not apply, so the caller falls through to the general path.
    """
    if expr.op not in ("=", "!="):
        return None
    if not (isinstance(expr.left, ColumnRef) and isinstance(expr.right, Literal)):
        return None
    if not isinstance(expr.right.value, str):
        return None

    try:
        column = table.column(expr.left.name)
    except KeyError:
        return None
    if not column.is_dictionary:
        return None

    matches = np.flatnonzero(column.dictionary == expr.right.value)
    if len(matches) == 0:
        # The literal is absent from the dictionary, so every row is decided.
        constant = expr.op == "!="
        return np.full(len(column.data), constant, dtype=np.bool_)

    code = matches[0]
    return column.data == code if expr.op == "=" else column.data != code


def _eval_binary(expr: BinaryOp, table: Table) -> np.ndarray:
    op = expr.op

    fast = _dict_equality_fast_path(expr, table)
    if fast is not None:
        return fast

    # Short-circuit is impossible when vectorised, but AND/OR still need both
    # sides coerced to boolean before combining.
    if op in ("and", "or"):
        left = _as_bool(eval_expr(expr.left, table))
        right = _as_bool(eval_expr(expr.right, table))
        return (left & right) if op == "and" else (left | right)

    left = eval_expr(expr.left, table)
    right = eval_expr(expr.right, table)

    if op == "=":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right

    if op in ("+", "-", "*", "/", "%"):
        lt, rt = _dtype_of_array(left), _dtype_of_array(right)
        if op == "+" and (lt is DType.STRING or rt is DType.STRING):
            raise ExecutionError("'+' does not concatenate strings in Quarry")
        promote(lt, rt)  # raises a clear TypeError on non-numeric operands
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "%":
            return left % right
        # True division, with x/0 yielding inf/nan rather than an exception.
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(left, dtype=np.float64) / np.asarray(
                right, dtype=np.float64
            )

    raise ExecutionError(f"unsupported operator {op!r}")


def _as_bool(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.number):
        return arr != 0
    raise ExecutionError("expected a boolean expression")


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------


def _factorize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map values to dense integer codes. Returns (codes, uniques)."""
    uniques, codes = np.unique(values, return_inverse=True)
    return codes.astype(np.int64, copy=False), uniques


def _group_ids(
    factorized: list[tuple[np.ndarray, np.ndarray]], n_rows: int
) -> tuple[np.ndarray, int, list[np.ndarray]]:
    """Assign each row a dense group id.

    Takes each key already reduced to (codes, uniques) so that dictionary
    columns can hand over their stored codes directly and skip factorisation
    entirely -- that is the single biggest win in the whole GROUP BY path.

    Multiple key columns are folded together one at a time, renumbering after
    each fold so the combined code stays dense and cannot overflow.
    """
    if not factorized:
        return np.zeros(n_rows, dtype=np.int64), 1, []

    codes_list = [c for c, _ in factorized]
    uniques_list = [u for _, u in factorized]

    combined = codes_list[0].astype(np.int64, copy=False)
    for codes in codes_list[1:]:
        width = int(codes.max()) + 1 if len(codes) else 1
        combined = combined * width + codes
        combined = np.unique(combined, return_inverse=True)[1].astype(np.int64)

    group_ids, representative = np.unique(combined, return_inverse=True)
    n_groups = len(group_ids)

    # Recover one representative row per group so key values can be emitted.
    first_row = np.zeros(n_groups, dtype=np.int64)
    order = np.argsort(representative, kind="stable")
    sorted_ids = representative[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_ids)) + 1))
    first_row[sorted_ids[starts]] = order[starts]

    # Decode one representative row per group back into key values.
    key_values = [
        uniques[codes[first_row]]
        for codes, uniques in zip(codes_list, uniques_list)
    ]
    return representative.astype(np.int64), n_groups, key_values


def _aggregate_one(
    agg: Aggregate, table: Table, group_ids: np.ndarray, n_groups: int
) -> np.ndarray:
    func = agg.func

    if func == "count":
        if isinstance(agg.arg, Star):
            return np.bincount(group_ids, minlength=n_groups).astype(np.int64)
        values = eval_expr(agg.arg, table)
        if np.issubdtype(values.dtype, np.floating):
            valid = ~np.isnan(values)          # COUNT(col) skips NULLs
            return np.bincount(group_ids[valid], minlength=n_groups).astype(np.int64)
        return np.bincount(group_ids, minlength=n_groups).astype(np.int64)

    values = eval_expr(agg.arg, table)

    if func in ("sum", "avg"):
        if not np.issubdtype(values.dtype, np.number):
            raise ExecutionError(f"{func.upper()} requires a numeric column")
        numeric = np.nan_to_num(values.astype(np.float64), nan=0.0)
        totals = np.bincount(group_ids, weights=numeric, minlength=n_groups)
        if func == "sum":
            return totals
        if np.issubdtype(values.dtype, np.floating):
            valid = ~np.isnan(values)
            counts = np.bincount(group_ids[valid], minlength=n_groups)
        else:
            counts = np.bincount(group_ids, minlength=n_groups)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)

    if func in ("min", "max"):
        return _extreme(values, group_ids, n_groups, is_min=(func == "min"))

    raise ExecutionError(f"unsupported aggregate {func!r}")


def _extreme(
    values: np.ndarray, group_ids: np.ndarray, n_groups: int, *, is_min: bool
) -> np.ndarray:
    """Grouped MIN/MAX.

    Sorting by group id turns the problem into contiguous runs, which lets
    NumPy's reduceat do the work in compiled code. `ufunc.at` would be the
    obvious alternative but it is roughly an order of magnitude slower.
    """
    if not np.issubdtype(values.dtype, np.number):
        # Object columns cannot use reduceat; fall back to a Python scan.
        out: list = [None] * n_groups
        better = (lambda a, b: a < b) if is_min else (lambda a, b: a > b)
        for gid, val in zip(group_ids.tolist(), values.tolist()):
            if out[gid] is None or better(val, out[gid]):
                out[gid] = val
        return np.array(out, dtype=object)

    order = np.argsort(group_ids, kind="stable")
    sorted_ids = group_ids[order]
    sorted_vals = values[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_ids)) + 1))
    # fmin/fmax rather than minimum/maximum: SQL's MIN and MAX ignore NULLs,
    # and a NULL here is a NaN. minimum would propagate it and wipe the group.
    reducer = (np.fmin if is_min else np.fmax) if np.issubdtype(
        values.dtype, np.floating
    ) else (np.minimum if is_min else np.maximum)
    reduced = reducer.reduceat(sorted_vals, starts)

    result = np.empty(n_groups, dtype=values.dtype)
    result[sorted_ids[starts]] = reduced
    return result


# ---------------------------------------------------------------------------
# Plan execution
# ---------------------------------------------------------------------------


def execute(node: PlanNode, source: Table) -> Table:
    """Run a plan against `source` and return the result table."""

    if isinstance(node, Scan):
        if node.columns:
            return source.project(node.columns)
        return source

    if isinstance(node, Filter):
        table = execute(node.input, source)
        mask = _as_bool(eval_expr(node.predicate, table))
        return table.filter(mask)

    if isinstance(node, Project):
        table = execute(node.input, source)
        return _project(table, node.items)

    if isinstance(node, HashAggregate):
        table = execute(node.input, source)
        return _hash_aggregate(table, node)

    if isinstance(node, Sort):
        table = execute(node.input, source)
        return _sort(table, node.order_by)

    if isinstance(node, Limit):
        table = execute(node.input, source)
        start = node.offset
        stop = min(start + node.count, table.num_rows)
        if start >= table.num_rows:
            return table.take(np.array([], dtype=np.int64))
        return table.take(np.arange(start, stop))

    raise ExecutionError(f"cannot execute plan node {type(node).__name__}")


def _project(table: Table, items: list[SelectItem]) -> Table:
    columns: list[Column] = []
    for item in items:
        if isinstance(item.expr, Star):
            columns.extend(table.columns[n] for n in table.schema.names)
            continue

        # A bare column reference passes the existing Column straight through,
        # so a dictionary column stays encoded instead of being decoded into a
        # million Python strings just to be renamed.
        if isinstance(item.expr, ColumnRef):
            source = table.column(item.expr.name)
            columns.append(
                Column(
                    item.output_name, source.dtype, source.data, source.dictionary
                )
            )
            continue

        values = eval_expr(item.expr, table)
        columns.append(Column(item.output_name, _dtype_of_array(values), values))
    return Table.from_columns(columns)


def _hash_aggregate(table: Table, node: HashAggregate) -> Table:
    # A dictionary column is *already* factorised -- its codes are exactly what
    # grouping needs, so reuse them instead of recomputing.
    factorized: list[tuple[np.ndarray, np.ndarray]] = []
    for expr in node.group_exprs:
        if isinstance(expr, ColumnRef):
            column = table.column(expr.name)
            if column.is_dictionary:
                factorized.append((column.data, column.dictionary))
                continue
        factorized.append(_factorize(eval_expr(expr, table)))

    group_ids, n_groups, key_values = _group_ids(factorized, table.num_rows)

    # Evaluate each distinct aggregate once, keyed by its printed form so that
    # `SUM(x) / COUNT(*)` does not compute SUM(x) twice.
    computed: dict[str, np.ndarray] = {}
    for agg in node.aggregates:
        key = str(agg)
        if key not in computed:
            computed[key] = _aggregate_one(agg, table, group_ids, n_groups)

    # Build a one-row-per-group table so the SELECT list can be evaluated
    # against it with the ordinary expression evaluator.
    columns: list[Column] = []
    for expr, values in zip(node.group_exprs, key_values):
        name = expr.name if isinstance(expr, ColumnRef) else str(expr)
        columns.append(Column(name, _dtype_of_array(values), values))
    for key, values in computed.items():
        columns.append(Column(key, _dtype_of_array(values), values))

    grouped = Table.from_columns(columns) if columns else Table(
        table.schema, {}, n_groups
    )

    # HAVING runs here, while the aggregate columns are still addressable by
    # their expression text -- once the SELECT list projects them to aliases,
    # `COUNT(*)` no longer exists under that name.
    if node.having is not None:
        mask = _as_bool(_eval_over_groups(node.having, grouped))
        grouped = grouped.filter(mask)

    out: list[Column] = []
    for item in node.items:
        if isinstance(item.expr, Star):
            raise ExecutionError("'*' cannot be combined with aggregates")
        values = _eval_over_groups(item.expr, grouped)
        out.append(Column(item.output_name, _dtype_of_array(values), values))
    return Table.from_columns(out)


def _eval_over_groups(expr: Expr, grouped: Table) -> np.ndarray:
    """Evaluate a SELECT-list expression against the aggregated table.

    Aggregate nodes are already-computed columns here, so they resolve by name.
    """
    if isinstance(expr, Aggregate):
        return grouped.column(str(expr)).data
    if isinstance(expr, ColumnRef):
        return grouped.column(expr.name).data
    if isinstance(expr, Literal):
        return eval_expr(expr, grouped)
    if isinstance(expr, UnaryOp):
        val = _eval_over_groups(expr.operand, grouped)
        return -val if expr.op == "-" else ~_as_bool(val)
    if isinstance(expr, BinaryOp):
        # Rebuild as a table-level binary op over resolved children.
        left = _eval_over_groups(expr.left, grouped)
        right = _eval_over_groups(expr.right, grouped)
        return _apply_binary(expr.op, left, right)
    raise ExecutionError(f"cannot evaluate {expr} after aggregation")


def _apply_binary(op: str, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if op in ("and", "or"):
        left, right = _as_bool(left), _as_bool(right)
        return (left & right) if op == "and" else (left | right)
    if op == "=":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "%":
        return left % right
    if op == "/":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(left, dtype=np.float64) / np.asarray(
                right, dtype=np.float64
            )
    raise ExecutionError(f"unsupported operator {op!r}")


def _sort_key(expr: Expr, table: Table) -> np.ndarray:
    """Values to sort by, as integers where possible.

    For a dictionary column the dictionary is ranked once (it holds distinct
    values only, so it is tiny) and each row becomes its key's rank. Sorting
    small integers is far cheaper than sorting object references, and rank
    order matches value order exactly.
    """
    if isinstance(expr, ColumnRef):
        try:
            column = table.column(expr.name)
        except KeyError:
            column = None
        if column is not None and column.is_dictionary:
            ranks = np.argsort(np.argsort(column.dictionary, kind="stable"))
            return ranks[column.data]
    return eval_expr(expr, table)


def _sort(table: Table, order_by: list[OrderByItem]) -> Table:
    if table.num_rows == 0:
        return table

    # np.lexsort takes keys in reverse priority order, so the primary sort key
    # must be passed last.
    keys = []
    for item in reversed(order_by):
        values = _sort_key(item.expr, table)
        if item.descending:
            if np.issubdtype(values.dtype, np.number):
                values = -values
            else:
                # Object arrays cannot be negated; rank then invert the ranks.
                _, codes = np.unique(values, return_inverse=True)
                values = -codes
        keys.append(values)

    indices = np.lexsort(tuple(keys))
    return table.take(indices)
