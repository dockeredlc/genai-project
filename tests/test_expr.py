import numpy as np
import pytest

from tawsp.expr import ExprError, evaluate, evaluate_array


@pytest.fixture
def env():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((8, 5))
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return {"W": W, "U": U, "S": S, "Vt": Vt, "d_mlp": 8}


def test_svd_factor(env):
    B = evaluate_array("-0.1 * S[0] * U[:, 0:1]", env)
    A = evaluate_array("Vt[0:1, :]", env)
    assert B.shape == (8, 1) and A.shape == (1, 5)
    assert np.allclose(B @ A, -0.1 * env["S"][0] * np.outer(env["U"][:, 0], env["Vt"][0]))


def test_builtins(env):
    assert evaluate_array("stack_cols(U[:, 0], U[:, 1])", env).shape == (8, 2)
    assert evaluate_array("stack_rows(Vt[0], -Vt[1])", env).shape == (2, 5)
    assert evaluate_array("basis(d_mlp, 3)", env).tolist() == [0, 0, 0, 1, 0, 0, 0, 0]
    assert np.allclose(evaluate_array("W[topk(abs(W[:, 0]), 2), :]", env), env["W"][np.argsort(-np.abs(env["W"][:, 0]))[:2]])
    assert evaluate("W.shape[0] * 2", env) == 16
    assert np.allclose(evaluate_array("normalize(W[0])", env), env["W"][0] / np.linalg.norm(env["W"][0]))
    assert np.allclose(evaluate_array("(U @ diag(S) @ Vt)", env), env["W"])
    assert evaluate_array("[[1, 2], [3, 4]]", {}).shape == (2, 2)
    assert np.allclose(evaluate_array("mat('X')", env, {"mat": lambda n: np.ones(3)}), np.ones(3))


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os')",
        "W.__class__",
        "(lambda: 1)()",
        "[x for x in W]",
        "zeros(10000, 10000)",
        "outer(ones(5000), ones(5000))",
        "W ** W",
        "nope + 1",
        "'a' + 'b'",
        "W if True else W",
        "W[0] < 1",
        "open('x')",
        "1" * 5000,
        "S.sum()",
        "reshape(ones(1000000), 1000, 1000, 1) @ ones(1, 3)",
        "W[zeros(2000, 1), zeros(1, 2000)]",
        "[ones(900000), ones(900000)]",
        "stack_cols(ones(600000), ones(600000))",
        "ones(2, 2, 2)",
    ],
)
def test_rejects_unsafe_or_invalid(env, expr):
    with pytest.raises(ExprError):
        evaluate(expr, env)


def test_rejects_non_finite(env):
    with pytest.raises(ExprError):
        evaluate_array("log(zeros(3))", env)
