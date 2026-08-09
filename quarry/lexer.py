"""SQL tokeniser.

Hand-written rather than regex-driven so that error positions stay exact --
a parser that can say "column 34" is far more pleasant to debug than one that
just says "syntax error".
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class TokenKind(Enum):
    KEYWORD = auto()
    IDENT = auto()
    NUMBER = auto()
    STRING = auto()
    OPERATOR = auto()
    PUNCT = auto()
    EOF = auto()


KEYWORDS = frozenset(
    {
        "select", "from", "where", "group", "by", "order", "having",
        "limit", "offset", "as", "and", "or", "not", "asc", "desc",
        "distinct", "true", "false", "null",
    }
)

# Longest-first so that '<=' wins over '<'.
_OPERATORS = ("<=", ">=", "!=", "<>", "=", "<", ">", "+", "-", "*", "/", "%")


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    text: str
    pos: int

    @property
    def lower(self) -> str:
        return self.text.lower()

    def is_keyword(self, *words: str) -> bool:
        return self.kind is TokenKind.KEYWORD and self.lower in words

    def __str__(self) -> str:
        return f"{self.kind.name}({self.text!r})"


class LexError(Exception):
    """Raised when the input contains something that is not a valid token."""


def tokenize(sql: str) -> list[Token]:
    tokens: list[Token] = []
    i, n = 0, len(sql)

    while i < n:
        ch = sql[i]

        if ch.isspace():
            i += 1
            continue

        # -- line comment
        if sql.startswith("--", i):
            while i < n and sql[i] != "\n":
                i += 1
            continue

        # -- identifier or keyword
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
            word = sql[start:i]
            kind = TokenKind.KEYWORD if word.lower() in KEYWORDS else TokenKind.IDENT
            tokens.append(Token(kind, word, start))
            continue

        # -- number
        if ch.isdigit() or (ch == "." and i + 1 < n and sql[i + 1].isdigit()):
            start = i
            seen_dot = False
            while i < n and (sql[i].isdigit() or (sql[i] == "." and not seen_dot)):
                if sql[i] == ".":
                    seen_dot = True
                i += 1
            tokens.append(Token(TokenKind.NUMBER, sql[start:i], start))
            continue

        # -- string literal, '' is an escaped quote
        if ch == "'":
            start = i
            i += 1
            buf = []
            while True:
                if i >= n:
                    raise LexError(f"unterminated string literal at position {start}")
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(sql[i])
                i += 1
            tokens.append(Token(TokenKind.STRING, "".join(buf), start))
            continue

        # -- double-quoted identifier
        if ch == '"':
            start = i
            i += 1
            buf = []
            while True:
                if i >= n:
                    raise LexError(f"unterminated quoted identifier at position {start}")
                if sql[i] == '"':
                    i += 1
                    break
                buf.append(sql[i])
                i += 1
            tokens.append(Token(TokenKind.IDENT, "".join(buf), start))
            continue

        # -- operator
        for op in _OPERATORS:
            if sql.startswith(op, i):
                tokens.append(Token(TokenKind.OPERATOR, op, i))
                i += len(op)
                break
        else:
            if ch in "(),.;":
                tokens.append(Token(TokenKind.PUNCT, ch, i))
                i += 1
            else:
                raise LexError(f"unexpected character {ch!r} at position {i}")

    tokens.append(Token(TokenKind.EOF, "", n))
    return tokens
