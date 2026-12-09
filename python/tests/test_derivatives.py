"""Numerical checks of the actual IPOPT callbacks, without a solver dependency."""
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmr._relaxation import build_model
from bmr.ipopt_common import debug_grad
from bmr.utils import check_inputs


def fixture():
    W = [np.array([[1., 0, -.2], [0, -.3, .1], [.1, .1, -.1]]),
         np.array([[.1, 0, .2], [-.2, .1, 0]])]
    b = [np.array([.1, -.2, -.8]), np.array([.1, -.1])]
    return check_inputs(W, b, [1, -1], [.1, .5, .9], .2, dict(
        Offset=.37, LB=[0, 0, 0, -.5, -.9, -1, .01, -.9],
        UB=[1, 1, 1, 1, .5, -.1, 1, .5]))[:6]


def verify(model, trials=100):
    for rows, cols in (model.jac_struct, model.hess_struct):
        assert len(set(zip(rows, cols))) == len(rows)
    assert np.all(model.hess_struct[0] >= model.hess_struct[1])
    errors = debug_grad(model, trials=trials)
    assert max(errors.values()) < 1e-7, errors
    rng = np.random.default_rng(37)
    x = rng.normal(size=model.nvar)
    lam = rng.normal(size=len(model.cl))
    _, mv, dense = model.slack(x, lam)
    S = dense()
    np.testing.assert_allclose(S, S.T)
    d = rng.normal(size=model.nx+1)
    np.testing.assert_allclose(mv(d), S @ d, atol=1e-12)
    # The affine part of the Lagrangian gives twice the first column of S.
    zero = np.zeros_like(x)
    J = sparse.coo_matrix((model.jacobian(zero), model.jac_struct),
                          shape=(len(model.cl), len(x)))
    expected = (model.gradient(x)+J.T @ lam)[:model.nx]
    np.testing.assert_allclose(2*S[1:, 0], expected, atol=1e-12)
    return errors


def test_all_derivatives():
    args = fixture()
    for norm in ("l2", "linf"):
        for full, lp in ((False, False), (True, False), (True, True)):
            model = build_model(*args, norm, full, lp, 1 if lp else 3)
            print(norm, full, lp, verify(model))


def test_empty_blocks():
    args = check_inputs([], [], [1,-1], [.5,.5], .1)[:6]
    for norm in ("l2", "linf"):
        model = build_model(*args, norm, True, True, 1)
        assert model.nl == (0 if norm == "l2" else 4)
        verify(model, 4)
    *args, p = fixture()
    p["UB"][3:] = 0
    p["LB"][3:] = -1
    model = build_model(*args, p, "l2", True, False, 1)
    assert len(model.post) == 0
    verify(model, 4)


if __name__ == "__main__":
    test_all_derivatives()
    test_empty_blocks()
