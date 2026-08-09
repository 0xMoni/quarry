"""Command-line interface.

    python -m quarry data.csv                    # interactive REPL
    python -m quarry data.csv -q "SELECT ..."    # single query
    python -m quarry data.csv -q "..." --explain # show the plan only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import Database, QuarryError
from .executor import ExecutionError
from .lexer import LexError
from .parser import ParseError

BANNER = """\
Quarry {version} -- columnar analytics engine
Loaded {table!r}: {rows:,} rows, {cols} columns

  .schema           show columns and types
  .explain <sql>    show the query plan
  .quit             exit
"""


def _table_name(path: Path) -> str:
    """Derive a SQL-safe table name from a filename."""
    stem = path.stem.replace("-", "_").replace(" ", "_")
    cleaned = "".join(ch for ch in stem if ch.isalnum() or ch == "_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned.lower()


def run_query(db: Database, sql: str, *, timed: bool = True) -> int:
    """Execute one query, printing the result or a readable error."""
    try:
        start = time.perf_counter()
        result = db.sql(sql)
        elapsed = time.perf_counter() - start
    except (ParseError, LexError) as exc:
        print(f"syntax error: {exc}", file=sys.stderr)
        return 1
    except (ExecutionError, QuarryError, KeyError, TypeError) as exc:
        message = str(exc).strip('"')
        print(f"error: {message}", file=sys.stderr)
        return 1

    print(result.to_string())
    if timed:
        print(f"({elapsed * 1000:.2f} ms)")
    return 0


def repl(db: Database, table: str) -> int:
    source = db.table(table)
    print(
        BANNER.format(
            version=__import__("quarry").__version__,
            table=table,
            rows=source.num_rows,
            cols=len(source.schema),
        )
    )

    buffer: list[str] = []
    while True:
        try:
            prompt = "quarry> " if not buffer else "   ...> "
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        stripped = line.strip()
        if not stripped and not buffer:
            continue

        if not buffer and stripped.startswith("."):
            command, _, rest = stripped.partition(" ")
            if command in (".quit", ".exit"):
                return 0
            if command == ".schema":
                for field in db.table(table).schema:
                    print(f"  {field.name:<24} {field.dtype}")
                continue
            if command == ".explain":
                try:
                    print(db.explain(rest))
                except Exception as exc:  # noqa: BLE001 - surfaced to the user
                    print(f"error: {exc}", file=sys.stderr)
                continue
            print(f"unknown command {command!r}", file=sys.stderr)
            continue

        buffer.append(line)
        # Statements run on a semicolon, so multi-line queries are natural.
        if not stripped.endswith(";"):
            continue

        sql = " ".join(buffer).strip().rstrip(";")
        buffer.clear()
        if sql:
            run_query(db, sql)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quarry", description="Run SQL against a CSV file, fast."
    )
    parser.add_argument("csv", type=Path, help="CSV file to load")
    parser.add_argument("-q", "--query", help="run one query and exit")
    parser.add_argument(
        "-t", "--table", help="table name (defaults to the filename stem)"
    )
    parser.add_argument(
        "--explain", action="store_true", help="print the plan instead of running it"
    )
    args = parser.parse_args(argv)

    if not args.csv.exists():
        print(f"error: no such file: {args.csv}", file=sys.stderr)
        return 1

    name = args.table or _table_name(args.csv)
    db = Database()
    try:
        db.read_csv(name, args.csv)
    except OSError as exc:
        print(f"error: could not read {args.csv}: {exc}", file=sys.stderr)
        return 1

    if args.query:
        if args.explain:
            try:
                print(db.explain(args.query))
                return 0
            except Exception as exc:  # noqa: BLE001 - surfaced to the user
                print(f"error: {exc}", file=sys.stderr)
                return 1
        return run_query(db, args.query)

    return repl(db, name)


if __name__ == "__main__":
    raise SystemExit(main())
