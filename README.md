# Quarry

A columnar analytics query engine written from scratch in Python. Point it at a
CSV and run real SQL against it — lexed, parsed, planned, and executed over
column-oriented storage.

**Median 5.0x faster than SQLite** on analytical queries over 1M rows, and 4.5x
at 5M rows. No pandas, no DuckDB, no query-engine dependencies — NumPy for
array primitives and nothing else.

```sql
quarry> SELECT region, COUNT(*) AS n, SUM(price * qty) AS revenue
   ...> FROM sales
   ...> WHERE qty > 2
   ...> GROUP BY region
   ...> ORDER BY revenue DESC
   ...> LIMIT 3;

region  | n      | revenue
--------+--------+------------
west    | 156231 | 47579334.36
central | 155374 | 47223708.42
north   | 155490 | 47011326.3
(3 rows)
(58.51 ms)
```

*(Real output — 1M-row dataset, 59 ms end to end.)*

## Quickstart

```bash
python -m venv .venv && ./.venv/bin/pip install numpy pytest

# interactive REPL
./.venv/bin/python -m quarry data.csv

# one-shot query
./.venv/bin/python -m quarry data.csv -q "SELECT region, SUM(price) AS t FROM data GROUP BY region"

# show the query plan without running it
./.venv/bin/python -m quarry data.csv -q "SELECT ..." --explain
```

As a library:

```python
import quarry

db = quarry.Database()
db.read_csv("sales", "sales.csv")
print(db.sql("SELECT region, AVG(price) AS avg FROM sales GROUP BY region").to_string())
```

## Benchmarks

1,000,000 rows, 42.8 MB, 7 columns. Both engines fully in memory, SQLite
unindexed, median of 5 runs after a warm-up. Reproduce with
`python benchmarks/benchmark.py --rows 1000000`.

| Query | Quarry | SQLite | Speedup |
|---|---:|---:|---:|
| `COUNT(*)` | 1.93 ms | 0.32 ms | **0.2x** |
| `SUM(price)` | 4.12 ms | 24.77 ms | **6.0x** |
| filter + count | 5.35 ms | 33.36 ms | **6.2x** |
| filter + aggregate | 6.99 ms | 42.96 ms | **6.1x** |
| `GROUP BY` 1 key | 53.16 ms | 274.10 ms | **5.2x** |
| `GROUP BY` + `COUNT` + `AVG` | 57.33 ms | 276.91 ms | **4.8x** |
| `GROUP BY` 2 keys | 102.89 ms | 497.27 ms | **4.8x** |
| `GROUP BY` + filter | 49.04 ms | 212.93 ms | **4.3x** |
| `MIN`/`MAX` grouped | 119.93 ms | 290.99 ms | **2.4x** |
| `GROUP BY` + `ORDER BY` + `LIMIT` | 57.96 ms | 311.59 ms | **5.4x** |
| | | **median** | **5.0x** |

At 5,000,000 rows the median holds at **4.5x**.

**SQLite wins on bare `COUNT(*)`, and that is fair.** It answers from table
metadata without scanning; Quarry actually counts. Special-casing it would be
a two-line change and pure benchmark-gaming, so it stays honest.

**This is not "SQLite is slow."** SQLite is a row-store built for transactional
work — reading one whole record at a time is exactly what it is good at. Quarry
is a column-store built for scans. The gap is the architectural consequence, on
the workload that favours columns. Run OLTP against Quarry and it would lose
badly; it has no indexes, no transactions, and no updates.

## The optimisation that mattered

The first working version was **2.5x slower than SQLite at `GROUP BY`** despite
being 6x faster at everything else. Profiling found one line:

```
np.unique on a 1,000,000-element object array : 655.7 ms   (5 distinct values)
np.unique on a 1,000,000-element int64 array  :  21.2 ms
```

Grouping by a string column meant sorting a million Python string *objects*.
Every comparison round-tripped through the interpreter — a 31x penalty for
storing text as pointers.

The fix was **dictionary encoding**, the same technique Parquet and Arrow use:
store each string column as `int32` codes plus a dictionary of distinct values,
so `data[i]` means `dictionary[data[i]]`. Grouping then reuses those codes
directly, because a dictionary column is *already factorised*.

| | before | after |
|---|---:|---:|
| `GROUP BY` 1 key | 731.15 ms | **53.16 ms** |
| `GROUP BY` 2 keys | 1364.41 ms | **102.89 ms** |
| median vs SQLite | 0.4x | **5.0x** |

A **13.8x** improvement on the single-key case, from changing how strings are
stored rather than how grouping works.

The same encoding then paid off twice more:

- `region = 'north'` compares one int32 against the code array instead of doing
  a million string comparisons.
- `ORDER BY region` ranks the dictionary once (it holds only distinct values,
  so it is tiny) and sorts small integers instead of object references.

## Architecture

```
SQL text
   │
   ├─ lexer.py      hand-written tokeniser, exact error positions
   ├─ parser.py     recursive descent, precedence climbing → AST
   ├─ planner.py    logical plan + projection pushdown
   └─ executor.py   vectorised operators over NumPy arrays
```

**Columnar storage.** One contiguous typed array per column. A scan over
`price` touches only the price array, never the six others sitting beside it in
a row-major layout.

**Vectorised execution.** Every operator works a column at a time. Evaluating
`price * quantity > 100` over a million rows is three NumPy calls over three
arrays, so the interpreter is entered once per *operator* rather than once per
*row*. That is the core difference from SQLite walking a million rows through
its virtual machine.

**Projection pushdown.** The planner computes the minimum set of columns a
query touches and tells the scan up front, so a query over two columns of a
forty-column file never materialises the other thirty-eight:

```
$ python -m quarry sales.csv --explain -q \
    "SELECT region, COUNT(*) AS n FROM sales WHERE qty > 1 GROUP BY region ORDER BY n DESC LIMIT 3"

Limit(3)
  Sort(n DESC)
    HashAggregate(groups=[region], aggs=[COUNT(*)])
      Filter((qty > 1))
        Scan(sales) [region, qty]        ← 2 of 7 columns read
```

**Hash aggregation.** Group keys are folded into dense integer ids, then
`np.bincount` computes `COUNT`, `SUM` and `AVG` in compiled code. `MIN`/`MAX`
sort by group id once and use `reduceat` over the resulting runs — roughly an
order of magnitude faster than `ufunc.at`, which is the obvious first approach.

## Supported SQL

```sql
SELECT   expr [AS alias], ... | *
FROM     table
WHERE    predicate
GROUP BY expr, ...
HAVING   predicate
ORDER BY expr [ASC|DESC], ...
LIMIT    n [OFFSET m]
```

- Aggregates: `COUNT(*)`, `COUNT(x)`, `SUM`, `AVG`, `MIN`, `MAX`
- Operators: `+ - * / %`, `= != <> < <= > >=`, `AND OR NOT`, parentheses
- Types: `int64`, `float64`, `bool`, `string` (dictionary encoded)
- Literals, column refs, arbitrary nested arithmetic
- Empty numeric cells become `NaN` and are skipped by aggregates, matching
  SQL `NULL` semantics

## Not supported

Being explicit about the edges, because a query engine that quietly returns
wrong answers is worse than one that refuses:

- **`JOIN`** — single-table queries only. The largest missing piece.
- **Subqueries, CTEs, window functions, `UNION`**
- **`DISTINCT`** — parsed, then ignored rather than rejected. The one place the
  engine is currently dishonest, and the next thing to fix.
- **`INSERT`/`UPDATE`/`DELETE`** — read-only by design
- **Indexes and transactions**
- **Three-valued logic** — `NULL` is `NaN`, so `NULL = NULL` is false rather
  than unknown. Correct for aggregates, not for strict SQL comparison semantics.
- **Strings in arithmetic** — rejected with a clear error rather than coerced

## Testing

```bash
./.venv/bin/python -m pytest tests/ -q
# 68 passed
```

Unit tests cover the lexer, parser, planner and executor. The more useful half
is **differential testing**: 17 queries run through both Quarry and SQLite with
results asserted equal.

```python
mine   = [tuple(_normalise(v) for v in row) for row in db.sql(sql).rows()]
theirs = [tuple(_normalise(v) for v in row) for row in sqlite.execute(sql)]
assert mine == theirs, f"divergence on: {sql}"
```

Hand-written expectations only prove the code does what its author expected.
Checking against a real database proves it does what SQL actually *means* — and
it is what caught two genuine bugs during development: `ORDER BY` on a `SELECT`
alias failing to resolve, and grouped `MIN`/`MAX` propagating `NaN` instead of
skipping nulls the way SQL requires.

Crucially, the whole suite still passed after the dictionary-encoding rewrite,
which is what made a change that touched storage, filtering, grouping, sorting
and projection safe to make.

## Project layout

```
quarry/
├── quarry/
│   ├── types.py        type system, schema, CSV type inference
│   ├── storage.py      columnar Table/Column, dictionary encoding
│   ├── lexer.py        SQL tokeniser
│   ├── ast_nodes.py    AST node definitions
│   ├── parser.py       recursive-descent parser
│   ├── planner.py      logical plan + projection pushdown
│   ├── executor.py     vectorised operators
│   └── cli.py          REPL and one-shot CLI
├── tests/              68 tests, incl. differential vs SQLite
└── benchmarks/         reproducible benchmark harness
```

## License

MIT
