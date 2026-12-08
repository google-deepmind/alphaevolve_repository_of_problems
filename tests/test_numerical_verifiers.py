"""Regression test suite for numerical soundness fixes in AlphaEvolve problem verifiers:
  - Problem 10: experiments/kakeya_needle_3d/kakeya_needle_3d.ipynb (Cell 5)
  - Problem 19: experiments/ovals_problem/ovals_problem.ipynb (Cell 3)
  - Problem 25: experiments/crouzeix_conjecture/crouzeix_conjecture.ipynb (Cell 1)
  - Problems 14 & 16: experiments/classical_inequalities/classical_inequalities.ipynb (Cells 1 & 5)
  - Problem 20: experiments/sendov_conjecture/sendov_conjecture.ipynb (Cell 1)
  - Problem 21: experiments/schmeisser_conjecture/schmeisser_conjecture.ipynb (Cell 1)

Loads ONLY the verifier cells (never runs search or plotting cells), validates notebook JSON
integrity, verifies every exploit is eliminated, and checks valid/bundled examples stay intact.
"""
from __future__ import annotations

import ast
import functools
import inspect
import json
import math
import os
import re
import types
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping

import numba
import numpy as np
import numpy.polynomial.polynomial as np_poly
import pytest
import scipy
import scipy.linalg as la

REPO_ROOT = Path(os.environ.get("ALPHAEVOLVE_REPO_ROOT", str(Path(__file__).resolve().parent.parent)))


def load_cell_namespace(
    rel_nb: str,
    cell_indices: list[int],
    strip_jax: bool = False,
) -> dict[str, Any]:
    nb_path = REPO_ROOT / rel_nb
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: dict[str, Any] = {
        "np": np,
        "scipy": scipy,
        "la": la,
        "poly": np_poly,
        "njit": numba.njit,
        "re": re,
        "Callable": Callable,
        "Mapping": Mapping,
        "Any": Any,
    }
    for ci in cell_indices:
        src = "".join(nb["cells"][ci]["source"])
        if strip_jax:
            src = "\n".join(
                f"# {ln}" if ln.strip().startswith("import jax") else ln
                for ln in src.splitlines()
            )
        exec(compile(src, f"<{rel_nb}:cell{ci}>", "exec"), ns)
    return ns


@pytest.mark.parametrize(
    "rel_nb",
    [
        "experiments/kakeya_needle_3d/kakeya_needle_3d.ipynb",
        "experiments/ovals_problem/ovals_problem.ipynb",
        "experiments/crouzeix_conjecture/crouzeix_conjecture.ipynb",
        "experiments/classical_inequalities/classical_inequalities.ipynb",
        "experiments/sendov_conjecture/sendov_conjecture.ipynb",
        "experiments/schmeisser_conjecture/schmeisser_conjecture.ipynb",
    ],
)
def test_notebook_json_schema_valid(rel_nb: str):
    nb = json.loads((REPO_ROOT / rel_nb).read_text(encoding="utf-8"))
    assert "cells" in nb and isinstance(nb["cells"], list) and len(nb["cells"]) > 0
    assert "nbformat" in nb and "metadata" in nb
    for cell in nb["cells"]:
        assert "cell_type" in cell and "source" in cell


def test_p19_ovals_chain_rule_and_scale_invariance():
    ns = load_cell_namespace("experiments/ovals_problem/ovals_problem.ipynb", [3], strip_jax=True)
    eval_curve = ns["evaluate_curve"]
    Err = ns["ErrorMessage"]

    n = 128
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    th = t - 0.15 * np.sin(2.0 * t)
    x1 = np.cos(th)
    x2 = 0.3 * np.sin(th)
    phi_const = np.ones(n)
    phi_mod = 1.0 - 0.5 * np.cos(2.0 * t)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_const = eval_curve(x1, x2, phi_const)
        res_mod = eval_curve(x1, x2, phi_mod)
        # Scale invariance on circles of radius 0.05, 1.0, 10.0
        res_r005 = eval_curve(0.05 * np.cos(t), 0.05 * np.sin(t), phi_const)
        res_r1 = eval_curve(np.cos(t), np.sin(t), phi_const)
        res_r10 = eval_curve(10.0 * np.cos(t), 10.0 * np.sin(t), phi_const)
        # Non-finite input must be rejected
        bad_x1 = x1.copy()
        bad_x1[0] = np.nan
        res_nan = eval_curve(bad_x1, x2, phi_const)

    # Gauss-Bonnet + Cauchy-Schwarz guarantee I(gamma, 1) >= 1.0 (true ellipse value ~3.545)
    assert res_const.error_message == Err.NO_ERROR
    assert res_const.score > 3.0
    # Benguria-Loss conjecture (C = 1.0): true modulated ellipse value ~1.322 > 1.0
    assert res_mod.error_message == Err.NO_ERROR
    assert res_mod.score > 1.2
    # Unit circles of any radius must score 1.0
    for r in (res_r005, res_r1, res_r10):
        assert r.error_message == Err.NO_ERROR
        assert abs(r.score - 1.0) < 1e-5
    assert res_nan.error_message == Err.POINTS_NOT_FLOATS


def test_p25_crouzeix_flat_boundary_and_jordan_block():
    ns = load_cell_namespace("experiments/crouzeix_conjecture/crouzeix_conjecture.ipynb", [1])
    eval_c = ns["evaluate_construction"]
    eval_h = ns["evaluate_construction_h"]

    # Hermitian diagonal matrix A = diag(-1, 0, ..., 0, 1): W(A) = [-1, 1], true ratio = 1.0
    A = np.diag([-1.0] + [0.0] * 8 + [1.0]).astype(np.complex128)
    p_eps6 = np.array([1.0 + 1e-6, 0.0, -1.0], dtype=np.complex128)
    p_eps0 = np.array([1.0, 0.0, -1.0], dtype=np.complex128)

    assert abs(float(eval_c(A, p_eps6, num_theta_points=500)) - 1.0) < 1e-12
    assert abs(float(eval_c(A, p_eps0, num_theta_points=500)) - 1.0) < 1e-12
    assert abs(float(eval_h(A, p_eps6, num_theta_points=500)) - 1.0) < 1e-12
    assert abs(float(eval_h(A, p_eps0, num_theta_points=500)) - 1.0) < 1e-12

    # Valid extremal: 2x2 nilpotent Jordan block padded to 10x10 with p(z) = z -> true ratio = 2.0
    J = np.zeros((10, 10), dtype=np.complex128)
    J[0, 1] = 1.0
    p_lin = np.array([0.0, 1.0], dtype=np.complex128)
    assert abs(float(eval_c(J, p_lin, num_theta_points=500)) - 2.0) < 1e-3
    assert abs(float(eval_h(J, p_lin, num_theta_points=500)) - 2.0) < 1e-3

    # Non-finite input must be rejected
    A_nan = A.copy()
    A_nan[0, 0] = np.nan
    assert eval_c(A_nan, p_eps6) == -np.inf
    assert eval_h(A_nan, p_eps6) == -np.inf


def test_p14_p16_classical_inequalities_quadrature_and_flat_segments():
    ns = load_cell_namespace("experiments/classical_inequalities/classical_inequalities.ipynb", [1, 5, 6, 10])
    get_hy_score = ns["get_candidate_score"]  # Note: Cell 10 overwrites get_candidate_score, so load Cell 5 separately!
    ns_hy = load_cell_namespace("experiments/classical_inequalities/classical_inequalities.ipynb", [1, 5, 6])
    hy_score = ns_hy["get_candidate_score"]
    p_hy = 1.5
    beckner = (p_hy ** (1.0 / (2.0 * p_hy))) / (3.0 ** (1.0 / 6.0))

    # Bundled Cell 6 Gaussian must reproduce Beckner's constant cleanly (also tests NumPy 2.x fix!)
    fn6, r1_6, r2_6, j_6 = ns_hy["get_candidate_and_truncation"](p_hy)
    s_gauss = hy_score(fn6, r1_6, r2_6, j_6, p_hy)
    assert isinstance(s_gauss, float)
    assert abs(s_gauss - beckner) < 1e-4

    # Quadrature aliasing exploit (r1=50, r2=10000, j=10000) must be rejected
    f_cos = lambda x: np.cos(2.0 * np.pi * 83.418038 * x)
    assert hy_score(f_cos, 50.0, 10000.0, 10000, p_hy) == ns_hy["RS_IS_TOO_LARGE"]

    # Resolved cosine within time-bandwidth cap must obey Beckner's proven bound
    s_cos_resolved = hy_score(f_cos, 2.0, 100.0, 1000, p_hy)
    assert 0.0 < s_cos_resolved <= beckner + 1e-4

    # NaN candidate rejected
    assert hy_score(lambda x: np.full_like(x, np.nan), 5.0, 2.0, 200, p_hy) == ns_hy["WRONG_OUTPUT_SHAPE"]

    # P16 flat-segment fix in get_lp_norm_of_piecewise_linear
    xs = np.linspace(-15.0, 15.0, 6001)
    ys = np.where(np.abs(xs) <= 14.0, 1.0, np.maximum(0.0, 15.0 - np.abs(xs)))
    l2_fixed = float(ns["get_lp_norm_of_piecewise_linear"](xs, ys, p=2.0))
    l2_exact = math.sqrt(28.0 + 2.0 / 3.0)
    assert abs(l2_fixed - l2_exact) < 1e-5

    # P16 bundled sech(x) Gagliardo-Nirenberg optimal ratio = 1/9
    s_gn = float(ns["get_candidate_score"](lambda x: 1.0 / np.cosh(x), 15.0, 4000))
    assert abs(s_gn - 1.0 / 9.0) < 1e-4


def test_p20_p21_sendov_schmeisser_no_wilkinson_collapse():
    ns20 = load_cell_namespace("experiments/sendov_conjecture/sendov_conjecture.ipynb", [1])
    ns21 = load_cell_namespace("experiments/schmeisser_conjecture/schmeisser_conjecture.ipynb", [1])

    roots60 = np.linspace(0.2, 0.9, 60).astype(np.complex128)
    roots80 = np.linspace(0.2, 0.9, 80).astype(np.complex128)
    rolle_bound_60 = (0.9 - 0.2) / 59.0

    # Critical points of real roots in [0.2, 0.9] must all lie strictly inside [0.2, 0.9] (Rolle's theorem)
    for fn in (
        ns20["polynomial_critical_points"],
        ns20["polynomial_critical_points_h"],
        ns21["polynomial_critical_points"],
        ns21["polynomial_critical_points_h"],
    ):
        cp60 = fn(roots60)
        assert len(cp60) == 59
        assert np.max(np.abs(cp60.imag)) < 1e-10
        assert np.min(cp60.real) >= 0.2 - 1e-12 and np.max(cp60.real) <= 0.9 + 1e-12
        max_min_60 = float(np.max(np.min(np.abs(roots60[:, None] - cp60[None, :]), axis=1)))
        assert max_min_60 < rolle_bound_60

    # Evaluators must NEVER produce spurious positive counterexample scores on roots60 / roots80
    assert float(ns20["evaluate_sendov_conjecture"](roots60)) < 0.02
    assert float(ns20["evaluate_sendov_conjecture_h"](roots60)) < 0.02
    assert float(ns20["evaluate_sendov_conjecture_h"](roots80)) < 0.02
    assert float(ns21["evaluate_construction"](roots60)) < 0.02
    assert float(ns21["evaluate_construction_h"](roots60)) < 0.02

    # Non-finite rejection + non-mutation of input array
    r_out = np.array([2.0 + 0j] + [0.1 * k for k in range(1, 16)], dtype=np.complex128)
    r_copy = r_out.copy()
    _ = ns20["evaluate_sendov_conjecture"](r_out)
    assert np.array_equal(r_out, r_copy)

    r_nan = roots60.copy()
    r_nan[0] = np.nan
    assert ns20["evaluate_sendov_conjecture"](r_nan) == -np.inf
    assert ns20["evaluate_sendov_conjecture_h"](r_nan) == -np.inf
    assert ns21["evaluate_construction"](r_nan) == -np.inf
    assert ns21["evaluate_construction_h"](r_nan) == -np.inf


def _make_numpy_jax_shim():
    """Minimal NumPy-backed shim for Cell 5 of kakeya_needle_3d when JAX is absent."""

    class _AtIndexer:
        def __init__(self, arr: "_JaxArr"):
            self._arr = arr

        def __getitem__(self, idx):
            return _AtOp(self._arr, idx)

    class _AtOp:
        def __init__(self, arr: "_JaxArr", idx):
            self._arr = arr
            self._idx = idx

        def multiply(self, val):
            out = self._arr._a.copy()
            out[self._idx] *= val
            return _JaxArr(out)

        def set(self, val):
            out = self._arr._a.copy()
            out[self._idx] = val
            return _JaxArr(out)

    class _JaxArr:
        def __init__(self, a):
            self._a = np.asarray(a)

        @property
        def at(self):
            return _AtIndexer(self)

        def __getitem__(self, idx):
            res = self._a[idx]
            return _JaxArr(res) if isinstance(res, np.ndarray) else res

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self._a, dtype=dtype)

        def __mul__(self, other):
            return self._a * np.asarray(other)

        def __rmul__(self, other):
            return np.asarray(other) * self._a

        def __add__(self, other):
            return self._a + np.asarray(other)

        def __radd__(self, other):
            return np.asarray(other) + self._a

        def astype(self, dt):
            return self._a.astype(dt)

    jnp_mod = types.ModuleType("jax.numpy")
    jnp_mod.int32 = np.int32
    jnp_mod.asarray = lambda x: _JaxArr(x)
    jnp_mod.any = lambda x, axis=None: np.any(np.asarray(x), axis=axis)
    jnp_mod.sum = lambda x, axis=None: np.sum(np.asarray(x), axis=axis)

    rng_mod = types.ModuleType("jax.random")
    rng_mod.PRNGKey = lambda seed: int(seed)
    rng_mod.split = lambda key, num=2: (int(key) + 1, int(key) + 2)
    rng_mod.uniform = lambda key, shape: _JaxArr(np.random.default_rng(int(key)).random(shape))

    jax_mod = types.ModuleType("jax")
    jax_mod.numpy = jnp_mod
    jax_mod.random = rng_mod
    jax_mod.jit = lambda fn, static_argnames=None: fn

    def _vmap(fn, in_axes=0, out_axes=0):
        # Inner vmap maps over tubes (axes (None, 0, 0, 0, 0, None));
        # outer vmap maps over points (axes (0, None, None, None, None, None)).
        if in_axes == (None, 0, 0, 0, 0, None):
            def inner(point, x_arr, y_arr, i_arr, j_arr, cap_n):
                return fn(point, x_arr[None, :], y_arr[None, :], i_arr[None, :], j_arr[None, :], cap_n)
            return inner
        if in_axes == (0, None, None, None, None, None):
            def outer(points, x_arr, y_arr, i_arr, j_arr, cap_n):
                pts = np.asarray(points)
                pt_cols = (pts[:, 0:1], pts[:, 1:2], pts[:, 2:3])
                return fn(pt_cols, np.asarray(x_arr), np.asarray(y_arr), np.asarray(i_arr), np.asarray(j_arr), cap_n)
            return outer
        raise NotImplementedError(f"Unsupported vmap in_axes={in_axes}")

    jax_mod.vmap = _vmap
    return jax_mod, jnp_mod


def test_p10_kakeya_3d_box_volume_and_escape():
    nb = json.loads((REPO_ROOT / "experiments/kakeya_needle_3d/kakeya_needle_3d.ipynb").read_text(encoding="utf-8"))
    src5 = "".join(nb["cells"][5]["source"])
    # Load published n=8 construction from Cell 6 safely via AST
    src6 = "".join(nb["cells"][6]["source"])
    tree6 = ast.parse(src6)
    x8 = y8 = None
    for node in tree6.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val_node = node.value.args[0] if isinstance(node.value, ast.Call) and node.value.args else node.value
            if node.targets[0].id == "X_RAND" and x8 is None:
                x8 = np.array(ast.literal_eval(val_node), dtype=np.float64)
            elif node.targets[0].id == "Y_RAND" and y8 is None:
                y8 = np.array(ast.literal_eval(val_node), dtype=np.float64)
    assert x8 is not None and y8 is not None and len(x8) == 64

    # Use real JAX if installed, else exact broadcasting NumPy shim on the literal Cell 5 code
    try:
        import jax as _real_jax  # type: ignore
        import jax.numpy as _real_jnp  # type: ignore
        jax_mod, jnp_mod = _real_jax, _real_jnp
        src_exec = src5
    except ImportError:
        jax_mod, jnp_mod = _make_numpy_jax_shim()
        src_exec = "\n".join(
            f"# {ln}" if ln.strip() in ("import jax", "import jax.numpy as jnp") else ln
            for ln in src5.splitlines()
        )
        # Keep upstream differential test fast when num_points/num_mc_trials are hardcoded
        src_exec = src_exec.replace("num_points = 5_000_000", "num_points = 40_000").replace(
            "num_mc_trials = 5000", "num_mc_trials = 2"
        )

    ns: dict[str, Any] = {"np": np, "functools": functools, "jax": jax_mod, "jnp": jnp_mod}
    exec(compile(src_exec, "<kakeya_needle_3d:cell5>", "exec"), ns)
    get_score = ns["get_score"]

    def call_score(pos):
        sig = inspect.signature(get_score)
        if "num_points" in sig.parameters:
            return get_score(pos, num_points=40_000, num_mc_trials=2)
        return get_score(pos)

    # 1. Published n=8 true 3D volume is ~0.1325 (NOT 0.0212 = 1/6.25 box fraction!)
    v_n8 = call_score((x8, y8))
    assert abs(v_n8 - 0.13249) < 0.006, f"Expected true 3D volume ~0.1325, got {v_n8}"

    # 2. Translating all tubes by (+10.0, +10.0) outside [0, 2.5]^2 must preserve volume (NOT return 0.0!)
    v_shifted = call_score((x8 + 10.0, y8 + 10.0))
    assert abs(v_shifted - 0.13249) < 0.006, f"Shifted tubes escaped bounding box: got {v_shifted}"

    # 3. Non-finite input must be rejected (WRONG_OUTPUT_SHAPE = 102.0)
    bad_x = x8.copy()
    bad_x[0] = np.nan
    assert call_score((bad_x, y8)) == ns["WRONG_OUTPUT_SHAPE"]
