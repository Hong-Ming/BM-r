"""IPOPT interface and solver-independent numerical checks."""
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from .presets import MONOTONE


def default_ipopt_options(max_iter=1000, display=True, extra=None):
    options = dict(max_iter=max_iter, tol=1e-6, constr_viol_tol=1e-6,
                   acceptable_tol=1e-3, acceptable_constr_viol_tol=1e-3,
                   linear_solver="mumps",
                   print_level=5 if display else 0, sb="yes")
    if not extra or "mu_strategy" not in extra:
        options.update(MONOTONE)
    options.update(extra or {})
    return options


# Optional per-iteration diagnostics (set by bench_ipopt_timing.py; None = off, solve unchanged).
DIAG = None


def _record_iteration(problem, iteration, mu, alpha_pr, inf_pr, inf_du):
    from time import perf_counter
    row = dict(solve=DIAG["solve"], iter=iteration, t=perf_counter()-DIAG["t0"], mu=mu,
               alpha_pr=alpha_pr, inf_pr_scaled=inf_pr, inf_du_scaled=inf_du)
    viol = problem.get_current_violations(scaled=False)
    if viol is None:
        raise RuntimeError("get_current_violations(scaled=False) returned None")
    norm = lambda v: float(np.max(np.abs(v))) if len(v) else 0.
    row["constr_viol"] = norm(viol["g_violation"])
    row["dual_inf"] = norm(viol["grad_lag_x"])
    row["compl"] = max(norm(viol[k]) for k in ("compl_x_L", "compl_x_U", "compl_g"))
    DIAG["rows"].append(row)


def solve_ipopt(x0, lb, ub, cl, cu, obj_fn, grad_fn, con_fn, jac_fn, jac_struct,
                hess_fn=None, hess_struct=None, ipopt_options=None, warm_start=None,
                constant_linear=False):
    import cyipopt

    history = []

    class Callbacks:
        objective = staticmethod(obj_fn)
        gradient = staticmethod(grad_fn)
        constraints = staticmethod(con_fn)
        jacobian = staticmethod(jac_fn)

        def jacobianstructure(self):
            return jac_struct

        def intermediate(self, mode, iteration, obj_val, inf_pr=None, inf_du=None, mu=None,
                         d_norm=None, regu=None, alpha_du=None, alpha_pr=None, *args):
            history[iteration:] = [obj_val]
            if DIAG is not None:
                _record_iteration(problem, iteration, mu, alpha_pr, inf_pr, inf_du)
            return True

    callbacks = Callbacks()
    options = default_ipopt_options(extra=ipopt_options)
    if constant_linear:
        for key in ("jac_c_constant", "jac_d_constant", "hessian_constant"):
            options.setdefault(key, "yes")
        if hess_fn is None:
            hess_struct = (np.empty(0, int), np.empty(0, int))
            hess_fn = lambda x, lam, sigma: np.empty(0)
    if hess_fn is None:
        options.setdefault("hessian_approximation", "limited-memory")
    else:
        callbacks.hessian = hess_fn
        callbacks.hessianstructure = lambda: hess_struct
    if DIAG is not None:
        DIAG["solve"] += 1
        options["output_file"] = f"{DIAG['prefix']}_solve{DIAG['solve']}.ipopt.log"
        options["file_print_level"] = 5
    problem = cyipopt.Problem(len(x0), len(cl), callbacks, lb, ub, cl, cu)
    try:
        if warm_start is not None:
            options["warm_start_init_point"] = "yes"
        for key, val in options.items():
            problem.add_option(key, val)
        x, info = problem.solve(x0, **(warm_start or {}))
    finally:
        problem.close()
    return x, info["obj_val"], info, np.asarray(history)


def min_eigenpair_syz(Syz_mv_fn, Syz_dense_fn, dim):
    """Return the smallest eigenvalue and its unit eigenvector."""
    if dim >= 3:
        op = LinearOperator((dim, dim), matvec=Syz_mv_fn, dtype=np.float64)
        try:
            values, vectors = eigsh(op, k=1, which="SA", maxiter=1000)
            return values[0], vectors[:, 0]
        except (ArpackNoConvergence, RuntimeError):
            pass
    values, vectors = linalg.eigh(Syz_dense_fn(), subset_by_index=(0, 0))
    return values[0], vectors[:, 0]


def debug_grad(model, trials=100, t=1e-6):
    """Return worst relative directional errors, including the independent S product."""
    rng = np.random.default_rng(91)
    errors = {}
    def record(name, actual, expected):
        err = np.linalg.norm(actual - expected) / max(1, np.linalg.norm(expected))
        errors[name] = max(err, errors.get(name, 0))

    def jac(x):
        return sparse.csr_matrix((model.jacobian(x), model.jac_struct),
                                 shape=(len(model.cl), model.nvar))

    eq = model.cl == model.cu
    for _ in range(trials):
        x, direction = rng.normal(size=(2, model.nvar))
        lam = rng.normal(size=len(eq))
        plus, minus = x + t*direction, x - t*direction
        record("obj", (model.objective(plus)-model.objective(minus))/(2*t),
               model.gradient(x) @ direction)
        fd = (model.constraints(plus)-model.constraints(minus))/(2*t)
        analytic = jac(x) @ direction
        record("ineq", fd[~eq], analytic[~eq])
        record("eq", fd[eq], analytic[eq])
        lower = sparse.csr_matrix((model.hessian(x, lam, 0.7), model.hess_struct),
                                  shape=(model.nvar, model.nvar))
        hv = (lower + lower.T - sparse.diags(lower.diagonal())) @ direction
        record("hess", (jac(plus)-jac(minus)).T @ lam / (2*t), hv)
        mv = model.curvature_mv(lam, direction.reshape(model.nx, -1, order="F"))
        record("hess_mv", mv.ravel(order="F"), hv)
    return errors
