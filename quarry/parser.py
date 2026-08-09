"""Recursive-descent SQL parser.

Grammar (the supported subset):

    select_stmt := SELECT select_list FROM ident
                   [WHERE expr]
                   [GROUP BY expr_list]
                   [HAVING expr]
                   [ORDER BY order_list]
                   [LIMIT int [OFFSET int]]

Precedence climbs from OR at the loosest to primary at the tightest, which is
what gives `a = 1 OR b = 2 AND c = 3` its conventional reading.
"""

from __future__ import annotations

from .ast_nodes import (
    AGGREGATE_NAMES,
    Aggregate,
    BinaryOp,
    ColumnRef,
    Expr,
    Literal,
    OrderByItem,
    SelectItem,
    SelectStmt,
    Star,
    UnaryOp,
)
from .lexer import Token, TokenKind, tokenize

_COMPARISONS = frozenset({"=", "!=", "<>", "<", "<=", ">", ">="})


class ParseError(Exception):
    """Raised when the token stream does not match the grammar."""


class Parser:
    def __init__(self, sql: str):
        self.sql = sql
        self.tokens = tokenize(sql)
        self.i = 0

    # ---- token helpers ----------------------------------------------------

    @property
    def current(self) -> Token:
        return self.tokens[self.i]

    def advance(self) -> Token:
        tok = self.tokens[self.i]
        if tok.kind is not TokenKind.EOF:
            self.i += 1
        return tok

    def at_keyword(self, *words: str) -> bool:
        return self.current.is_keyword(*words)

    def at_punct(self, ch: str) -> bool:
        return self.current.kind is TokenKind.PUNCT and self.current.text == ch

    def accept_keyword(self, *words: str) -> bool:
        if self.at_keyword(*words):
            self.advance()
            return True
        return False

    def expect_keyword(self, word: str) -> Token:
        if not self.at_keyword(word):
            raise ParseError(
                f"expected {word.upper()} at position {self.current.pos}, "
                f"found {self.current.text!r}"
            )
        return self.advance()

    def expect_punct(self, ch: str) -> Token:
        if not self.at_punct(ch):
            raise ParseError(
                f"expected {ch!r} at position {self.current.pos}, "
                f"found {self.current.text!r}"
            )
        return self.advance()

    def expect_ident(self) -> str:
        tok = self.current
        # Bare keywords are allowed as identifiers where unambiguous, so that a
        # column innocently named "count" does not break the parse.
        if tok.kind in (TokenKind.IDENT, TokenKind.KEYWORD):
            self.advance()
            return tok.text
        raise ParseError(
            f"expected identifier at position {tok.pos}, found {tok.text!r}"
        )

    # ---- entry point ------------------------------------------------------

    def parse(self) -> SelectStmt:
        stmt = self.parse_select()
        if self.at_punct(";"):
            self.advance()
        if self.current.kind is not TokenKind.EOF:
            raise ParseError(
                f"unexpected trailing input {self.current.text!r} "
                f"at position {self.current.pos}"
            )
        return stmt

    def parse_select(self) -> SelectStmt:
        self.expect_keyword("select")
        items = self.parse_select_list()

        self.expect_keyword("from")
        from_table = self.expect_ident()

        where = None
        if self.accept_keyword("where"):
            where = self.parse_expr()

        group_by: list[Expr] = []
        if self.at_keyword("group"):
            self.advance()
            self.expect_keyword("by")
            group_by = self.parse_expr_list()

        having = None
        if self.accept_keyword("having"):
            having = self.parse_expr()

        order_by: list[OrderByItem] = []
        if self.at_keyword("order"):
            self.advance()
            self.expect_keyword("by")
            order_by = self.parse_order_list()

        limit = offset = None
        if self.accept_keyword("limit"):
            limit = self.parse_int("LIMIT")
            if self.accept_keyword("offset"):
                offset = self.parse_int("OFFSET")

        return SelectStmt(
            items=items,
            from_table=from_table,
            where=where,
            group_by=group_by,
            having=having,
            order_by=order_by,
            limit=limit,
            offset=offset,
        )

    def parse_int(self, ctx: str) -> int:
        tok = self.current
        if tok.kind is not TokenKind.NUMBER or "." in tok.text:
            raise ParseError(
                f"{ctx} expects an integer at position {tok.pos}, found {tok.text!r}"
            )
        self.advance()
        return int(tok.text)

    def parse_select_list(self) -> list[SelectItem]:
        items = [self.parse_select_item()]
        while self.at_punct(","):
            self.advance()
            items.append(self.parse_select_item())
        return items

    def parse_select_item(self) -> SelectItem:
        if self.current.kind is TokenKind.OPERATOR and self.current.text == "*":
            self.advance()
            return SelectItem(Star())

        expr = self.parse_expr()
        alias = None
        if self.accept_keyword("as"):
            alias = self.expect_ident()
        elif self.current.kind is TokenKind.IDENT:
            # Alias without AS, e.g. `SELECT price total`.
            alias = self.advance().text
        return SelectItem(expr, alias)

    def parse_expr_list(self) -> list[Expr]:
        exprs = [self.parse_expr()]
        while self.at_punct(","):
            self.advance()
            exprs.append(self.parse_expr())
        return exprs

    def parse_order_list(self) -> list[OrderByItem]:
        items = [self.parse_order_item()]
        while self.at_punct(","):
            self.advance()
            items.append(self.parse_order_item())
        return items

    def parse_order_item(self) -> OrderByItem:
        expr = self.parse_expr()
        descending = False
        if self.accept_keyword("desc"):
            descending = True
        else:
            self.accept_keyword("asc")
        return OrderByItem(expr, descending)

    # ---- expressions, loosest binding first -------------------------------

    def parse_expr(self) -> Expr:
        return self.parse_or()

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.at_keyword("or"):
            self.advance()
            left = BinaryOp("or", left, self.parse_and())
        return left

    def parse_and(self) -> Expr:
        left = self.parse_not()
        while self.at_keyword("and"):
            self.advance()
            left = BinaryOp("and", left, self.parse_not())
        return left

    def parse_not(self) -> Expr:
        if self.at_keyword("not"):
            self.advance()
            return UnaryOp("not", self.parse_not())
        return self.parse_comparison()

    def parse_comparison(self) -> Expr:
        left = self.parse_additive()
        while self.current.kind is TokenKind.OPERATOR and self.current.text in _COMPARISONS:
            op = self.advance().text
            op = "!=" if op == "<>" else op
            left = BinaryOp(op, left, self.parse_additive())
        return left

    def parse_additive(self) -> Expr:
        left = self.parse_multiplicative()
        while self.current.kind is TokenKind.OPERATOR and self.current.text in ("+", "-"):
            op = self.advance().text
            left = BinaryOp(op, left, self.parse_multiplicative())
        return left

    def parse_multiplicative(self) -> Expr:
        left = self.parse_unary()
        while self.current.kind is TokenKind.OPERATOR and self.current.text in ("*", "/", "%"):
            op = self.advance().text
            left = BinaryOp(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> Expr:
        if self.current.kind is TokenKind.OPERATOR and self.current.text == "-":
            self.advance()
            return UnaryOp("-", self.parse_unary())
        if self.current.kind is TokenKind.OPERATOR and self.current.text == "+":
            self.advance()
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        tok = self.current

        if self.at_punct("("):
            self.advance()
            inner = self.parse_expr()
            self.expect_punct(")")
            return inner

        if tok.kind is TokenKind.NUMBER:
            self.advance()
            return Literal(float(tok.text) if "." in tok.text else int(tok.text))

        if tok.kind is TokenKind.STRING:
            self.advance()
            return Literal(tok.text)

        if tok.is_keyword("true", "false"):
            self.advance()
            return Literal(tok.lower == "true")

        if tok.is_keyword("null"):
            self.advance()
            return Literal(None)

        if tok.kind in (TokenKind.IDENT, TokenKind.KEYWORD):
            name = self.advance().text
            # A '(' immediately after a name makes it a function call.
            if self.at_punct("("):
                return self.parse_function_call(name)
            return ColumnRef(name)

        raise ParseError(
            f"unexpected token {tok.text!r} at position {tok.pos}"
        )

    def parse_function_call(self, name: str) -> Expr:
        self.expect_punct("(")
        lowered = name.lower()

        if lowered not in AGGREGATE_NAMES:
            raise ParseError(
                f"unknown function {name!r} -- supported: "
                f"{', '.join(sorted(AGGREGATE_NAMES)).upper()}"
            )

        if self.current.kind is TokenKind.OPERATOR and self.current.text == "*":
            self.advance()
            arg: Expr = Star()
            if lowered != "count":
                raise ParseError(f"{name.upper()}(*) is not valid -- only COUNT(*) is")
        else:
            self.accept_keyword("distinct")  # parsed then ignored; see README
            arg = self.parse_expr()

        self.expect_punct(")")
        return Aggregate(lowered, arg)


def parse(sql: str) -> SelectStmt:
    """Parse one SELECT statement."""
    return Parser(sql).parse()
