"""Test suite for Quarry.

The interesting tests are at the bottom: `TestAgainstSQLite` runs the same SQL
through both engines and asserts the answers match. Hand-written expectations
prove the code does what its author expected; differential tests prove it does
what SQL actually means.
"""

from __future__ import annotations

import csv
import math
import sqlite3

import numpy as np
import pytest

import quarry
from quarry.ast_nodes import Aggregate, BinaryOp, ColumnRef, Literal
from quarry.lexer import LexError, TokenKind, tokenize
from quarry.parser import ParseError, parse
from quarry.storage import Table
from quarry.types import DType

ROWS = [
    # id, region, product,   price, qty, active
    (1, "north", "widget", 10.5, 3, "true"),
    (2, "south", "gadget", 20.0, 1, "true"),
    (3, "north", "widget", 5.25, 10, "false"),
    (4, "east", "doohickey", 7.75, 2, "true"),
    (5, "south", "widget", 15.0, 4, "true"),
    (6, "north", "gadget", 2.5, 7, "false"),
]
HEADER = ["id", "region", "product", "price", "qty", "active"]


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "sales.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(ROWS)
    return path


@pytest.fixture
def db(csv_path):
    database = quarry.Database()
    database.read_csv("sales", csv_path)
    return database


# ---------------------------------------------------------------------------


class TestLexer:
    def test_basic_tokens(self):
        kinds = [t.kind for t in tokenize("SELECT a FROM t")]
        assert kinds == [
            TokenKind.KEYWORD,
            TokenKind.IDENT,
            TokenKind.KEYWORD,
            TokenKind.IDENT,
            TokenKind.EOF,
        ]

    def test_longest_operator_wins(self):
        assert [t.text for t in tokenize("a <= b")][1] == "<="
        assert [t.text for t in tokenize("a < b")][1] == "<"

    def test_string_literal_with_escaped_quote(self):
        tokens = tokenize("'it''s'")
        assert tokens[0].kind is TokenKind.STRING
        assert tokens[0].text == "it's"

    def test_numbers(self):
        assert [t.text for t in tokenize("1 2.5 .75")][:3] == ["1", "2.5", ".75"]

    def test_line_comment_skipped(self):
        assert [t.text for t in tokenize("a -- comment\nb")][:2] == ["a", "b"]

    def test_unterminated_string(self):
        with pytest.raises(LexError, match="unterminated"):
            tokenize("'oops")

    def test_unexpected_character(self):
        with pytest.raises(LexError, match="unexpected character"):
            tokenize("a @ b")


class TestParser:
    def test_minimal_select(self):
        stmt = parse("SELECT a FROM t")
        assert stmt.from_table == "t"
        assert stmt.items[0].expr == ColumnRef("a")

    def test_alias_with_and_without_as(self):
        assert parse("SELECT a AS b FROM t").items[0].alias == "b"
        assert parse("SELECT a b FROM t").items[0].alias == "b"

    def test_and_binds_tighter_than_or(self):
        stmt = parse("SELECT * FROM t WHERE a = 1 OR b = 2 AND c = 3")
        assert isinstance(stmt.where, BinaryOp)
        assert stmt.where.op == "or"          # OR is the root, so AND bound first
        assert stmt.where.right.op == "and"

    def test_arithmetic_precedence(self):
        stmt = parse("SELECT a + b * c FROM t")
        expr = stmt.items[0].expr
        assert expr.op == "+"
        assert expr.right.op == "*"

    def test_parentheses_override_precedence(self):
        expr = parse("SELECT (a + b) * c FROM t").items[0].expr
        assert expr.op == "*"
        assert expr.left.op == "+"

    def test_aggregate_and_star(self):
        stmt = parse("SELECT COUNT(*), SUM(x) FROM t")
        assert isinstance(stmt.items[0].expr, Aggregate)
        assert stmt.items[0].expr.func == "count"
        assert stmt.items[1].expr.func == "sum"

    def test_full_clause_set(self):
        stmt = parse(
            "SELECT a, COUNT(*) AS n FROM t WHERE x > 1 GROUP BY a "
            "HAVING COUNT(*) > 2 ORDER BY n DESC LIMIT 10 OFFSET 5"
        )
        assert stmt.where is not None
        assert stmt.group_by == [ColumnRef("a")]
        assert stmt.having is not None
        assert stmt.order_by[0].descending is True
        assert (stmt.limit, stmt.offset) == (10, 5)

    def test_negative_literal(self):
        assert parse("SELECT -1 FROM t").items[0].expr.operand == Literal(1)

    def test_missing_from(self):
        with pytest.raises(ParseError, match="expected FROM"):
            parse("SELECT a")

    def test_unknown_function(self):
        with pytest.raises(ParseError, match="unknown function"):
            parse("SELECT frobnicate(a) FROM t")

    def test_trailing_garbage(self):
        with pytest.raises(ParseError, match="trailing"):
            parse("SELECT a FROM t garbage extra")


class TestStorage:
    def test_type_inference(self, csv_path):
        table = Table.from_csv(csv_path)
        types = {f.name: f.dtype for f in table.schema}
        assert types["id"] is DType.INT64
        assert types["region"] is DType.STRING
        assert types["price"] is DType.FLOAT64
        assert types["active"] is DType.BOOL

    def test_row_count(self, csv_path):
        assert Table.from_csv(csv_path).num_rows == len(ROWS)

    def test_empty_numeric_widens_to_float(self, tmp_path):
        path = tmp_path / "holes.csv"
        path.write_text("n\n1\n\n3\n", encoding="utf-8")
        table = Table.from_csv(path)
        # An int column with a gap must widen so NaN can represent the gap.
        assert table.schema.field("n").dtype is DType.FLOAT64
        assert math.isnan(table.column("n").data[1])

    def test_ragged_rows_are_padded(self, tmp_path):
        path = tmp_path / "ragged.csv"
        path.write_text("a,b\n1,2\n3\n", encoding="utf-8")
        table = Table.from_csv(path)
        assert table.num_rows == 2

    def test_unknown_column_message_lists_options(self, csv_path):
        table = Table.from_csv(csv_path)
        with pytest.raises(KeyError, match="no such column"):
            table.column("nope")


class TestExecution:
    def test_select_star(self, db):
        assert db.sql("SELECT * FROM sales").num_rows == 6

    def test_projection(self, db):
        result = db.sql("SELECT region, price FROM sales")
        assert list(result.schema.names) == ["region", "price"]

    def test_filter(self, db):
        result = db.sql("SELECT id FROM sales WHERE price > 10")
        assert sorted(r[0] for r in result.rows()) == [1, 2, 5]

    def test_compound_predicate(self, db):
        result = db.sql(
            "SELECT id FROM sales WHERE price > 5 AND active = true"
        )
        assert sorted(r[0] for r in result.rows()) == [1, 2, 4, 5]

    def test_computed_column(self, db):
        result = db.sql("SELECT price * qty AS revenue FROM sales WHERE id = 1")
        assert result.column("revenue").data[0] == pytest.approx(31.5)

    def test_group_by_count(self, db):
        result = db.sql("SELECT region, COUNT(*) AS n FROM sales GROUP BY region")
        assert dict(result.rows()) == {"north": 3, "south": 2, "east": 1}

    def test_group_by_sum(self, db):
        result = db.sql("SELECT region, SUM(price) AS t FROM sales GROUP BY region")
        assert dict(result.rows())["south"] == pytest.approx(35.0)

    def test_group_by_avg(self, db):
        result = db.sql("SELECT region, AVG(qty) AS a FROM sales GROUP BY region")
        assert dict(result.rows())["north"] == pytest.approx(20 / 3)

    def test_min_max(self, db):
        result = db.sql(
            "SELECT region, MIN(price) AS lo, MAX(price) AS hi "
            "FROM sales GROUP BY region"
        )
        by_region = {r[0]: (r[1], r[2]) for r in result.rows()}
        assert by_region["north"] == pytest.approx((2.5, 10.5))

    def test_multi_key_group_by(self, db):
        result = db.sql(
            "SELECT region, product, COUNT(*) AS n FROM sales GROUP BY region, product"
        )
        assert result.num_rows == 5

    def test_global_aggregate_without_group_by(self, db):
        result = db.sql("SELECT COUNT(*) AS n, SUM(qty) AS q FROM sales")
        assert result.num_rows == 1
        assert list(result.rows())[0] == (6, 27)

    def test_having(self, db):
        result = db.sql(
            "SELECT region, COUNT(*) AS n FROM sales GROUP BY region HAVING COUNT(*) > 1"
        )
        assert dict(result.rows()) == {"north": 3, "south": 2}

    def test_order_by_alias(self, db):
        result = db.sql(
            "SELECT region, SUM(price) AS total FROM sales "
            "GROUP BY region ORDER BY total DESC"
        )
        assert [r[0] for r in result.rows()] == ["south", "north", "east"]

    def test_order_by_ascending_default(self, db):
        result = db.sql("SELECT price FROM sales ORDER BY price")
        prices = [r[0] for r in result.rows()]
        assert prices == sorted(prices)

    def test_order_by_string_descending(self, db):
        result = db.sql("SELECT region FROM sales ORDER BY region DESC")
        regions = [r[0] for r in result.rows()]
        assert regions == sorted(regions, reverse=True)

    def test_limit_and_offset(self, db):
        assert db.sql("SELECT id FROM sales ORDER BY id LIMIT 2").num_rows == 2
        result = db.sql("SELECT id FROM sales ORDER BY id LIMIT 2 OFFSET 4")
        assert [r[0] for r in result.rows()] == [5, 6]

    def test_limit_past_end_is_clamped(self, db):
        assert db.sql("SELECT id FROM sales LIMIT 999").num_rows == 6

    def test_offset_past_end_is_empty(self, db):
        assert db.sql("SELECT id FROM sales LIMIT 5 OFFSET 99").num_rows == 0

    def test_empty_result_keeps_schema(self, db):
        result = db.sql("SELECT region FROM sales WHERE price > 1000")
        assert result.num_rows == 0
        assert list(result.schema.names) == ["region"]


class TestPlanner:
    def test_projection_pushdown_narrows_scan(self, db):
        plan = db.explain("SELECT region FROM sales WHERE price > 1")
        # Only the two referenced columns should reach the scan.
        assert "Scan(sales) [region, price]" in plan

    def test_star_disables_pushdown(self, db):
        assert "Scan(sales) [*]" in db.explain("SELECT * FROM sales")

    def test_plan_shape(self, db):
        plan = db.explain(
            "SELECT region, COUNT(*) AS n FROM sales WHERE qty > 1 "
            "GROUP BY region ORDER BY n DESC LIMIT 3"
        )
        order = [line.strip().split("(")[0] for line in plan.splitlines()]
        assert order == ["Limit", "Sort", "HashAggregate", "Filter", "Scan"]

    def test_aggregates_deduplicated(self, db):
        plan = db.explain(
            "SELECT region, COUNT(*) AS n FROM sales GROUP BY region HAVING COUNT(*) > 1"
        )
        assert plan.count("COUNT(*)") == 2  # once in aggs, once in having


class TestErrors:
    def test_unknown_column(self, db):
        with pytest.raises(KeyError, match="no such column"):
            db.sql("SELECT nope FROM sales")

    def test_unknown_table(self, db):
        with pytest.raises(quarry.QuarryError, match="no such table"):
            db.sql("SELECT a FROM missing")

    def test_order_by_unprojected_column_explains_itself(self, db):
        with pytest.raises(KeyError, match="requires 'price' in the SELECT list"):
            db.sql("SELECT region FROM sales ORDER BY price")

    def test_sum_of_string_rejected(self, db):
        with pytest.raises(quarry.ExecutionError, match="numeric"):
            db.sql("SELECT SUM(region) AS s FROM sales")

    def test_arithmetic_on_string_rejected(self, db):
        with pytest.raises(TypeError, match="numeric"):
            db.sql("SELECT region - 1 AS x FROM sales")


# ---------------------------------------------------------------------------
# Differential testing: the same SQL, two engines, identical answers.
# ---------------------------------------------------------------------------


QUERIES = [
    "SELECT COUNT(*) AS n FROM sales",
    "SELECT SUM(price) AS s FROM sales",
    "SELECT AVG(qty) AS a FROM sales",
    "SELECT MIN(price) AS lo, MAX(price) AS hi FROM sales",
    "SELECT region, COUNT(*) AS n FROM sales GROUP BY region ORDER BY region",
    "SELECT region, SUM(price) AS s FROM sales GROUP BY region ORDER BY region",
    "SELECT region, AVG(price) AS a FROM sales GROUP BY region ORDER BY region",
    "SELECT region, MIN(qty) AS lo, MAX(qty) AS hi FROM sales GROUP BY region ORDER BY region",
    "SELECT product, SUM(price * qty) AS revenue FROM sales GROUP BY product ORDER BY product",
    "SELECT region, product, COUNT(*) AS n FROM sales GROUP BY region, product ORDER BY region, product",
    "SELECT region, COUNT(*) AS n FROM sales WHERE price > 5 GROUP BY region ORDER BY region",
    "SELECT region, COUNT(*) AS n FROM sales GROUP BY region HAVING COUNT(*) > 1 ORDER BY region",
    "SELECT id, price FROM sales WHERE price > 5 AND qty < 5 ORDER BY id",
    "SELECT id FROM sales WHERE price > 20 OR qty > 8 ORDER BY id",
    "SELECT id, price * qty AS revenue FROM sales ORDER BY revenue DESC",
    "SELECT id FROM sales ORDER BY id LIMIT 3",
    "SELECT id FROM sales ORDER BY id LIMIT 2 OFFSET 3",
]


@pytest.fixture
def sqlite_conn(csv_path):
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE sales "
        "(id INTEGER, region TEXT, product TEXT, price REAL, qty INTEGER, active TEXT)"
    )
    conn.executemany("INSERT INTO sales VALUES (?,?,?,?,?,?)", ROWS)
    conn.commit()
    return conn


def _normalise(value):
    """Compare across engines without tripping over int/float or NumPy types."""
    if value is None:
        return None
    if isinstance(value, (np.integer, np.floating, int, float)):
        as_float = float(value)
        return None if math.isnan(as_float) else round(as_float, 9)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return str(value)


class TestAgainstSQLite:
    @pytest.mark.parametrize("sql", QUERIES)
    def test_matches_sqlite(self, db, sqlite_conn, sql):
        mine = [tuple(_normalise(v) for v in row) for row in db.sql(sql).rows()]
        theirs = [
            tuple(_normalise(v) for v in row)
            for row in sqlite_conn.execute(sql).fetchall()
        ]
        assert mine == theirs, f"divergence on: {sql}"
