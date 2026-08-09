"""Benchmark Quarry against SQLite on analytical queries.

What this measures, precisely:

  * Both engines hold all data in memory. Nothing touches disk during timing.
  * SQLite has no indexes. For full-table aggregations that is the fair
    setup -- an index does not help a query that must read every row anyway.
  * Load time is reported separately from query time, because they answer
    different questions.
  * Each query runs `--repeat` times and the *median* is reported, so one
    unlucky GC pause does not decide the result.

What it does not show: that SQLite is bad. SQLite is a row-store built for
transactional work, and this is a column-store built for scans. The gap is the
expected architectural consequence, not a defect.

    python benchmarks/benchmark.py --rows 1000000
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import quarry  # noqa: E402

REGIONS = ["north", "south", "east", "west", "central"]
PRODUCTS = ["widget", "gadget", "doohickey", "gizmo", "sprocket", "cog"]
CHANNELS = ["online", "retail", "wholesale"]

QUERIES = [
    ("count", "SELECT COUNT(*) AS n FROM sales"),
    ("sum", "SELECT SUM(price) AS total FROM sales"),
    ("filter+count", "SELECT COUNT(*) AS n FROM sales WHERE price > 50"),
    (
        "filter+agg",
        "SELECT SUM(price) AS total FROM sales WHERE price > 50 AND qty < 5",
    ),
    (
        "group by 1",
        "SELECT region, SUM(price) AS total FROM sales GROUP BY region",
    ),
    (
        "group by 1 + count",
        "SELECT region, COUNT(*) AS n, AVG(price) AS avg_price "
        "FROM sales GROUP BY region",
    ),
    (
        "group by 2",
        "SELECT region, product, COUNT(*) AS n FROM sales GROUP BY region, product",
    ),
    (
        "group by + filter",
        "SELECT region, SUM(price * qty) AS revenue FROM sales "
        "WHERE qty > 2 GROUP BY region",
    ),
    (
        "min/max",
        "SELECT region, MIN(price) AS lo, MAX(price) AS hi FROM sales GROUP BY region",
    ),
    (
        "group + order + limit",
        "SELECT product, SUM(price * qty) AS revenue FROM sales "
        "GROUP BY product ORDER BY revenue DESC LIMIT 3",
    ),
]


def generate_csv(path: Path, rows: int, seed: int = 7) -> None:
    """Write a deterministic synthetic sales dataset."""
    rng = np.random.default_rng(seed)
    region = rng.integers(0, len(REGIONS), rows)
    product = rng.integers(0, len(PRODUCTS), rows)
    channel = rng.integers(0, len(CHANNELS), rows)
    price = np.round(rng.uniform(1, 100, rows), 2)
    qty = rng.integers(1, 10, rows)
    discount = np.round(rng.uniform(0, 0.4, rows), 3)

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["id", "region", "product", "channel", "price", "qty", "discount"]
        )
        writer.writerows(
            zip(
                range(rows),
                (REGIONS[i] for i in region),
                (PRODUCTS[i] for i in product),
                (CHANNELS[i] for i in channel),
                price,
                qty,
                discount,
            )
        )


def time_it(fn, repeat: int) -> float:
    """Median wall-clock seconds over `repeat` runs, after one warm-up."""
    fn()  # warm-up, so neither engine pays first-call costs in the numbers
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def load_sqlite(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE sales (id INTEGER, region TEXT, product TEXT, "
        "channel TEXT, price REAL, qty INTEGER, discount REAL)"
    )
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader)
        conn.executemany("INSERT INTO sales VALUES (?,?,?,?,?,?,?)", reader)
    conn.commit()
    return conn


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--csv", type=Path, default=Path("/tmp/quarry_bench.csv"))
    parser.add_argument(
        "--keep", action="store_true", help="do not delete the generated CSV"
    )
    args = parser.parse_args()

    path = args.csv
    if not path.exists() or path.stat().st_size == 0:
        print(f"generating {args.rows:,} rows -> {path} ...", flush=True)
        generate_csv(path, args.rows)
    size_mb = path.stat().st_size / 1e6
    print(f"dataset: {args.rows:,} rows, {size_mb:.1f} MB on disk\n")

    print("loading ...", flush=True)
    start = time.perf_counter()
    db = quarry.Database()
    db.read_csv("sales", path)
    quarry_load = time.perf_counter() - start

    start = time.perf_counter()
    conn = load_sqlite(path)
    sqlite_load = time.perf_counter() - start

    print(f"  quarry  {quarry_load:7.3f} s")
    print(f"  sqlite  {sqlite_load:7.3f} s")
    print()

    header = f"{'query':<24} {'quarry':>11} {'sqlite':>11} {'speedup':>9}"
    print(header)
    print("-" * len(header))

    speedups = []
    for name, sql in QUERIES:
        try:
            q_time = time_it(lambda s=sql: db.sql(s), args.repeat)
            s_time = time_it(
                lambda s=sql: conn.execute(s).fetchall(), args.repeat
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"{name:<24} {'-':>11} {'-':>11}   {type(exc).__name__}: {exc}")
            continue

        ratio = s_time / q_time if q_time > 0 else float("inf")
        speedups.append(ratio)
        print(
            f"{name:<24} {q_time * 1000:9.2f}ms {s_time * 1000:9.2f}ms "
            f"{ratio:8.1f}x"
        )

    if speedups:
        print("-" * len(header))
        print(
            f"{'median speedup':<24} {'':>11} {'':>11} "
            f"{statistics.median(speedups):8.1f}x"
        )

    if not args.keep and path.exists():
        path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
