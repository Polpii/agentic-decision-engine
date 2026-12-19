"""A small, safe expression language for policy rules.

Rules are parsed with :mod:`ast` and only whitelisted syntax is accepted, so a policy file can
read facts and compare them but cannot call code, reach attributes of Python objects or loop.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any


class PolicyExpressionError(ValueError):
    """Raised for unsupported syntax or unknown facts."""


_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


_Facts = Mapping[str, Any]
_Evaluator = Callable[[_Facts], Any]

_ALLOWED = (
    ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.BinOp, ast.Compare,
    ast.Name, ast.Attribute, ast.Constant, ast.List, ast.Tuple, ast.Load, *_BINARY, *_COMPARE,
)  # fmt: skip


class Expression:
    """A compiled rule condition, e.g. ``action.type == 'isolate' and node.criticality > 0.7``."""

    def __init__(self, source: str) -> None:
        self.source = source
        try:
            tree = ast.parse(source, mode="eval").body
        except SyntaxError as exc:
            raise PolicyExpressionError(f"cannot parse {source!r}: {exc.msg}") from exc
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED):
                raise PolicyExpressionError(f"{type(node).__name__} is not allowed in {source!r}")
        self._evaluate = self._compile(tree)

    def evaluate(self, facts: _Facts) -> bool:
        return bool(self._evaluate(facts))

    def _compile(self, node: ast.AST) -> _Evaluator:
        """Turn the tree into nested closures once, because rules run thousands of times."""
        match node:
            case ast.Constant(value=value):
                return lambda facts: value
            case ast.Name(id=name):
                return lambda facts: self._lookup(facts, name)
            case ast.Attribute(value=inner, attr=name):
                scope = self._compile(inner)
                return lambda facts: self._lookup(scope(facts), name)
            case ast.List(elts=items) | ast.Tuple(elts=items):
                parts = [self._compile(x) for x in items]
                return lambda facts: [part(facts) for part in parts]
            case ast.BoolOp(op=op, values=values):
                parts = [self._compile(v) for v in values]
                if isinstance(op, ast.And):
                    return lambda facts: all(part(facts) for part in parts)
                return lambda facts: any(part(facts) for part in parts)
            case ast.UnaryOp(op=op, operand=operand):
                value_of = self._compile(operand)
                if isinstance(op, ast.Not):
                    return lambda facts: not value_of(facts)
                return lambda facts: -value_of(facts)
            case ast.BinOp(left=left, op=op, right=right):
                apply, a, b = _BINARY[type(op)], self._compile(left), self._compile(right)
                return lambda facts: apply(a(facts), b(facts))
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                first = self._compile(left)
                steps = [
                    (_COMPARE[type(op)], self._compile(c))
                    for op, c in zip(ops, comparators, strict=True)
                ]

                def compare(facts: _Facts) -> bool:
                    value = first(facts)
                    for test, operand in steps:
                        other = operand(facts)
                        if not test(value, other):
                            return False
                        value = other
                    return True

                return compare
        raise PolicyExpressionError(f"cannot compile {ast.dump(node)}")

    def _lookup(self, scope: Any, name: str) -> Any:
        try:
            return scope[name]
        except (KeyError, TypeError, IndexError):
            raise PolicyExpressionError(f"unknown fact {name!r} in {self.source!r}") from None
