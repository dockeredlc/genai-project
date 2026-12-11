"""A small, safe numeric expression language for building patch factors.

Weight-space programming lets the editor *program* an edit instead of typing
hundreds of numbers, e.g. ``B = "-0.1 * S[0] * U[:, 0:1]"``, ``A = "Vt[0:1, :]"``.
Expressions are parsed with :mod:`ast` and evaluated by walking a whitelist of node
types. Python's ``eval`` is never called; there are no attribute lookups (except
``.T`` / ``.shape``), loops, comprehensions, lambdas, imports or randomness. Array
sizes are bounded before every allocation. The editor therefore cannot reach the
model, the data, or the file system, and cannot run hidden candidate searches.
Its only window onto the student is the budgeted tool interface.
"""

from __future__ import annotations

import ast
import contextvars
import math
from typing import Any, Callable

import numpy as np

MAX_EXPR_CHARS = 4000
MAX_NODES = 800
MAX_ELEMS = 1_000_000
MAX_NDIM = 2  # factors are vectors or matrices; higher-rank arrays only enable blow-ups
MAX_INDEX_LEN = 4096  # longest integer index array (editable dims are <= 256)


class ExprError(ValueError):
    pass


# The element limit in force for the expression being evaluated (evaluate(max_elems=...)): MAX_ELEMS unless a caller
# with larger matrices asks for more (Part 4: GPT-3 Small's MLP matrices alone have 2.36M entries).
_ELEMS_LIMIT: contextvars.ContextVar[int] = contextvars.ContextVar("tawsp_expr_max_elems", default=MAX_ELEMS)


def _size_ok(shape: tuple[int, ...]) -> None:
    if len(shape) > MAX_NDIM:
        raise ExprError(f"arrays may have at most {MAX_NDIM} dimensions (got shape {tuple(shape)})")
    n = 1
    for s in shape:
        n *= int(s)
    limit = _ELEMS_LIMIT.get()
    if n > limit:
        raise ExprError(f"result would have {n} elements (limit {limit})")


def _as_int(x: Any, what: str = "index") -> int:
    if isinstance(x, (bool, np.bool_)):
        raise ExprError(f"{what} must be an integer")
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return int(x)
    if isinstance(x, np.ndarray) and x.ndim == 0:
        return _as_int(x.item(), what)
    raise ExprError(f"{what} must be an integer, got {x!r}")


def _vec(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 2 and 1 in a.shape:
        a = a.reshape(-1)
    if a.ndim != 1:
        raise ExprError(f"expected a vector, got shape {a.shape}")
    return a


def _shape_args(args: tuple[Any, ...]) -> tuple[int, ...]:
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        args = tuple(args[0])
    shape = tuple(_as_int(a, "shape") for a in args)
    if any(s < 0 for s in shape):
        raise ExprError("negative dimension")
    _size_ok(shape)
    return shape


def _normalize(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ExprError("normalize() of a (near-)zero array")
    return a / n


def _basis(n: Any, i: Any) -> np.ndarray:
    n_, i_ = _as_int(n, "n"), _as_int(i, "i")
    _size_ok((n_,))
    if not 0 <= i_ < n_:
        raise ExprError(f"basis index {i_} out of range for size {n_}")
    v = np.zeros(n_)
    v[i_] = 1.0
    return v


def _outer(u: Any, v: Any) -> np.ndarray:
    a, b = _vec(u), _vec(v)
    _size_ok((a.size, b.size))
    return np.outer(a, b)


def _stack(axis: int) -> Callable[..., np.ndarray]:
    def f(*vs: Any) -> np.ndarray:
        if len(vs) == 1 and isinstance(vs[0], (list, tuple)):
            vs = tuple(vs[0])
        if not vs:
            raise ExprError("nothing to stack")
        vecs = [_vec(v) for v in vs]
        _size_ok((sum(v.size for v in vecs),))
        return np.stack(vecs, axis=axis)

    return f


def _reduce(fn: Callable[..., Any]) -> Callable[..., Any]:
    def f(x: Any, axis: Any = None, keepdims: bool = False) -> Any:
        ax = None if axis is None else _as_int(axis, "axis")
        return fn(np.asarray(x, dtype=np.float64), axis=ax, keepdims=bool(keepdims))

    return f


def _eye(n: Any) -> np.ndarray:
    n_ = _as_int(n, "n")
    _size_ok((n_, n_))
    return np.eye(n_)


def _diag(v: Any) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 1:
        _size_ok((a.size, a.size))
    return np.diag(a)


def _arange(*args: Any) -> np.ndarray:
    ints = [_as_int(a, "arange argument") for a in args]
    r = range(*ints)
    _size_ok((len(r),))
    return np.arange(*ints)


def _linspace(a: Any, b: Any, n: Any) -> np.ndarray:
    n_ = _as_int(n, "n")
    _size_ok((n_,))
    return np.linspace(float(a), float(b), n_)


def _reshape(x: Any, *shape: Any) -> np.ndarray:
    return np.reshape(np.asarray(x, dtype=np.float64), _shape_args(shape))


def _concat(*xs: Any, axis: Any = 0) -> np.ndarray:
    if len(xs) == 1 and isinstance(xs[0], (list, tuple)):
        xs = tuple(xs[0])
    arrs = [np.asarray(x, dtype=np.float64) for x in xs]
    _size_ok((sum(a.size for a in arrs),))
    return np.concatenate(arrs, axis=_as_int(axis, "axis"))


def _quiet(fn: Callable[..., Any], x: Any) -> Any:
    with np.errstate(all="ignore"):
        return fn(np.asarray(x, dtype=np.float64))


def _topk(x: Any, k: Any) -> np.ndarray:
    a = _vec(x)
    k_ = _as_int(k, "k")
    return np.argsort(-a, kind="stable")[: max(k_, 0)]


BASE_FUNCS: dict[str, Callable[..., Any]] = {
    "zeros": lambda *s: np.zeros(_shape_args(s)),
    "ones": lambda *s: np.ones(_shape_args(s)),
    "eye": _eye,
    "basis": _basis,
    "outer": _outer,
    "normalize": _normalize,
    "col": lambda x: np.asarray(x, dtype=np.float64).reshape(-1, 1),
    "row": lambda x: np.asarray(x, dtype=np.float64).reshape(1, -1),
    "stack_cols": _stack(1),
    "stack_rows": _stack(0),
    "concat": _concat,
    "reshape": _reshape,
    "transpose": lambda x: np.transpose(np.asarray(x, dtype=np.float64)),
    "dot": lambda a, b: float(np.dot(_vec(a), _vec(b))),
    "norm": lambda x: float(np.linalg.norm(np.asarray(x, dtype=np.float64))),
    "sqrt": lambda x: np.sqrt(np.asarray(x, dtype=np.float64)),
    "abs": lambda x: np.abs(np.asarray(x, dtype=np.float64)),
    "sign": lambda x: np.sign(np.asarray(x, dtype=np.float64)),
    "exp": lambda x: np.exp(np.clip(np.asarray(x, dtype=np.float64), -50, 50)),
    "log": lambda x: _quiet(np.log, x),
    "tanh": lambda x: np.tanh(np.asarray(x, dtype=np.float64)),
    "clip": lambda x, lo, hi: np.clip(np.asarray(x, dtype=np.float64), float(lo), float(hi)),
    "maximum": lambda a, b: np.maximum(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)),
    "minimum": lambda a, b: np.minimum(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)),
    "mean": _reduce(np.mean),
    "std": _reduce(np.std),
    "sum": _reduce(np.sum),
    "max": _reduce(np.max),
    "min": _reduce(np.min),
    "diag": _diag,
    "arange": _arange,
    "linspace": _linspace,
    "argsort": lambda x: np.argsort(_vec(x), kind="stable"),
    "topk": _topk,
    "flip": lambda x: np.flip(np.asarray(x, dtype=np.float64)),
    "pi": lambda: math.pi,
}

_BINOPS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
}


class _Evaluator:
    def __init__(self, env: dict[str, Any], funcs: dict[str, Callable[..., Any]]):
        self.env = env
        self.funcs = funcs
        self.nodes = 0

    def visit(self, node: ast.AST) -> Any:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise ExprError(f"expression too complex (> {MAX_NODES} nodes)")
        method = getattr(self, f"v_{type(node).__name__}", None)
        if method is None:
            raise ExprError(f"syntax not allowed: {type(node).__name__}")
        out = method(node)
        if isinstance(out, np.ndarray):
            _size_ok(out.shape)
        return out

    def v_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def v_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float, str)):
            raise ExprError(f"constant not allowed: {node.value!r}")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ExprError("non-finite constant")
        return node.value

    def v_Name(self, node: ast.Name) -> Any:
        if node.id in self.env:
            v = self.env[node.id]
            return v.copy() if isinstance(v, np.ndarray) else v
        if node.id in self.funcs:
            raise ExprError(f"'{node.id}' is a function; call it, e.g. {node.id}(...)")
        raise ExprError(f"unknown name '{node.id}'. Available: {sorted(self.env)}")

    def v_UnaryOp(self, node: ast.UnaryOp) -> Any:
        v = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -np.asarray(v, dtype=np.float64) if isinstance(v, np.ndarray) else -v
        if isinstance(node.op, ast.UAdd):
            return v
        raise ExprError(f"operator not allowed: {type(node.op).__name__}")

    def v_BinOp(self, node: ast.BinOp) -> Any:
        a = self.visit(node.left)
        b = self.visit(node.right)
        if isinstance(a, str) or isinstance(b, str):
            raise ExprError("arithmetic on strings")
        if isinstance(node.op, ast.MatMult):
            A, B = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
            if A.ndim == 0 or B.ndim == 0:
                raise ExprError("@ needs arrays")
            out_shape = (A.shape[0] if A.ndim == 2 else 1, B.shape[-1] if B.ndim == 2 else 1)
            _size_ok(out_shape)
            try:
                return A @ B
            except ValueError as e:
                raise ExprError(f"matmul shape mismatch {A.shape} @ {B.shape}") from e
        if isinstance(node.op, ast.Pow):
            if isinstance(b, np.ndarray) or not isinstance(b, (int, float)) or abs(b) > 8:
                raise ExprError("power exponent must be a scalar constant with |p| <= 8")
            return np.power(np.asarray(a, dtype=np.float64), b)
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise ExprError(f"operator not allowed: {type(node.op).__name__}")
        A, B = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        try:
            shape = np.broadcast_shapes(A.shape, B.shape)
        except ValueError as e:
            raise ExprError(f"shape mismatch {A.shape} vs {B.shape}") from e
        _size_ok(shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = op(A, B)
        return out if isinstance(out, np.ndarray) and out.ndim else float(out)

    def v_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            raise ExprError("only plain function calls are allowed, e.g. normalize(x)")
        fn = self.funcs.get(node.func.id)
        if fn is None:
            raise ExprError(f"unknown function '{node.func.id}'. Available: {sorted(self.funcs)}")
        args = []
        for a in node.args:
            if isinstance(a, ast.Starred):
                raise ExprError("*args not allowed")
            args.append(self.visit(a))
        kwargs = {}
        for kw in node.keywords:
            if kw.arg not in ("axis", "keepdims"):
                raise ExprError(f"keyword '{kw.arg}' not allowed (only axis=, keepdims=)")
            kwargs[kw.arg] = self.visit(kw.value)
        try:
            out = fn(*args, **kwargs)
        except ExprError:
            raise
        except Exception as e:  # noqa: BLE001 - surface numpy errors as editor feedback
            raise ExprError(f"{node.func.id}(...) failed: {e}") from e
        if isinstance(out, np.ndarray):
            _size_ok(out.shape)
        return out

    def v_List(self, node: ast.List) -> Any:
        items = [self.visit(e) for e in node.elts]
        _size_ok((sum(int(np.size(x)) for x in items),))
        try:
            arr = np.asarray(items, dtype=np.float64)
        except (ValueError, TypeError) as e:
            raise ExprError(f"ragged or non-numeric list literal: {e}") from e
        _size_ok(arr.shape)
        return arr

    def v_Tuple(self, node: ast.Tuple) -> Any:
        return tuple(self.visit(e) for e in node.elts)

    def v_Attribute(self, node: ast.Attribute) -> Any:
        v = self.visit(node.value)
        if node.attr == "T":
            return np.transpose(np.asarray(v, dtype=np.float64))
        if node.attr == "shape":
            return tuple(int(s) for s in np.shape(v))
        raise ExprError(f"attribute '.{node.attr}' not allowed (only .T and .shape)")

    def v_Slice(self, node: ast.Slice) -> slice:
        def part(x: ast.AST | None) -> int | None:
            return None if x is None else _as_int(self.visit(x), "slice bound")

        return slice(part(node.lower), part(node.upper), part(node.step))

    def v_Subscript(self, node: ast.Subscript) -> Any:
        value = self.visit(node.value)
        key = self._index(node.slice)
        try:
            if isinstance(value, tuple):
                return value[key]  # .shape[0]
            arr = np.asarray(value, dtype=np.float64)
            keys = key if isinstance(key, tuple) else (key,)
            arrays = [k for k in keys if isinstance(k, np.ndarray)]
            if arrays:
                # advanced indexing: each index array is 1-D and short, so the result is bounded by
                # (index length) x (size of the remaining axes); check before allocating
                n_rest = int(np.prod([d for d, k in zip(arr.shape, keys) if not isinstance(k, np.ndarray)] + list(arr.shape[len(keys):]))) if arr.ndim else 1
                _size_ok((max(len(a) for a in arrays), max(n_rest, 1)))
            return arr[key]
        except (IndexError, TypeError) as e:
            raise ExprError(f"bad index: {e}") from e

    def _index(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Tuple):
            return tuple(self._index(e) for e in node.elts)
        if isinstance(node, ast.Slice):
            return self.v_Slice(node)
        v = self.visit(node)
        if isinstance(v, np.ndarray):
            if v.ndim != 1 or len(v) > MAX_INDEX_LEN:
                raise ExprError(f"index arrays must be 1-D with at most {MAX_INDEX_LEN} entries")
            if v.dtype.kind == "f":
                if not np.all(np.mod(v, 1) == 0):
                    raise ExprError("array index must contain integers")
                return v.astype(np.int64)
            return v
        return _as_int(v)


def evaluate(expr: str, env: dict[str, Any], funcs: dict[str, Callable[..., Any]] | None = None,
             max_chars: int = MAX_EXPR_CHARS, max_elems: int | None = None) -> Any:
    if max_elems is not None and max_elems != _ELEMS_LIMIT.get():
        token = _ELEMS_LIMIT.set(int(max_elems))
        try:
            return evaluate(expr, env, funcs, max_chars)
        finally:
            _ELEMS_LIMIT.reset(token)
    if not isinstance(expr, str):
        raise ExprError("expression must be a string")
    if len(expr) > max_chars:
        raise ExprError(f"expression longer than {max_chars} characters")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprError(f"syntax error: {e.msg} (col {e.offset})") from e
    all_funcs = dict(BASE_FUNCS)
    all_funcs.update(funcs or {})
    overlap = set(env) & set(all_funcs)
    if overlap:
        raise ExprError(f"names shadow functions: {sorted(overlap)}")
    return _Evaluator(env, all_funcs).visit(tree)


def evaluate_array(expr: str, env: dict[str, Any], funcs: dict[str, Callable[..., Any]] | None = None,
                   max_chars: int = MAX_EXPR_CHARS, max_elems: int | None = None) -> np.ndarray:
    out = np.asarray(evaluate(expr, env, funcs, max_chars, max_elems), dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ExprError("expression produced non-finite values")
    return out


LANGUAGE_REFERENCE = """\
Factor expressions use a tiny, safe numpy-like language (no imports, loops, or attribute access beyond .T and .shape).
Variables for the target matrix: W (out x in), U, S, Vt (thin SVD: W = U @ diag(S) @ Vt),
M = W - W_prev (its movement since the previous round) with thin SVD MU, MS, MVt (M = MU @ diag(MS) @ MVt),
d_model, d_mlp, n_head, head_dim. Functions: zeros(m,n), ones(m,n), eye(n), basis(n,i),
outer(u,v), normalize(x), col(x), row(x), stack_cols(v1,v2), stack_rows(v1,v2), concat(...,axis=),
reshape(x,m,n), transpose(x), dot(a,b), norm(x), sqrt, abs, sign, exp, log, tanh, clip(x,lo,hi),
maximum, minimum, mean/std/sum/max/min(x, axis=), diag, arange, linspace, argsort, topk(x,k),
flip, mat("L1.mlp.fc") (read another editable matrix). Operators: + - * / @ ** (scalar exponent),
indexing/slicing like U[:, 0:2], W[3, :], x[topk(x, 4)], and .T / .shape.
A 1-D B is treated as a column (out x 1) and a 1-D A as a row (1 x in)."""
