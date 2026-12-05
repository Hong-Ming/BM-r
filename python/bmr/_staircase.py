"""Rank staircase and SDP certificate shared by the four BM formulations."""
import numpy as np

from ._relaxation import build_model
from .ipopt_common import default_ipopt_options, min_eigenpair_syz
from .utils import check_inputs, initial_activations


def staircase(weight, bias, cost, image, radius, params, norm, full):
    *args, p, _, _ = check_inputs(weight, bias, cost, image, radius, params)
    rng = np.random.default_rng(p["Seed"])
    u, pgd = initial_activations(*args, p, norm, rng)
    rank0, nx = p["StartSearchRank"], len(u)
    v = p["InitV0"]
    if v is None:
        v = 1e-10*rng.standard_normal((nx, rank0-1))
    x = np.r_[u, v.ravel(order="F")]
    limit = 1000 if p["MaxIterations"] is None else p["MaxIterations"]
    options = default_ipopt_options(limit, p["Display"], p["IpoptOptions"])
    lift_options = options | p["LiftIpoptOptions"]
    warm, history = None, []
    for rank in range(rank0, p["MaxSearchRank"]+1):
        model = build_model(*args, p, norm, full, False, rank)
        x, obj, info, trace = model.solve(x, options if rank == rank0 else lift_options, p["Debug"], warm)
        u = x[:nx]
        lam = info["mult_g"]
        s0, mv, dense = model.slack(x, lam)
        eigval, eigvec = min_eigenpair_syz(mv, dense, nx+1)
        # b_linear in the certificate is minus IPOPT's upper bound.
        rhs = model.cu[:model.nl]
        finite = np.isfinite(rhs)
        dual = -rhs[finite] @ lam[:model.nl][finite]
        bquad = np.bincount(model.groups, model.center**2, minlength=model.ng)-model.radius**2
        dual += bquad @ lam[model.nl:model.nl+model.ng]
        gap = abs(model.c @ u-dual+s0)
        feas = max(0., -eigval)
        lower = obj-gap-feas*(1+x @ x)
        iters = max(0, len(trace)-1)
        fopt = dict(pgd=pgd, bm=obj, epsilon_gap=gap, epsilon_feas=feas,
                    status=info["status"], iters=iters)
        history.append(dict(iter=iters, bm=trace, r=rank))
        if p["Display"]:
            model.report_kkt(x, lam)
            print(f"rank {rank}, objective {obj:.10g}, bound {lower:.10g}, gap {gap:.3g}")
        if feas <= 1e-6 or rank == p["MaxSearchRank"]:
            break
        x = np.r_[x, 0.01*(eigvec[0]*u+eigvec[1:])]
        if p["WarmStartDuals"]:
            warm = dict(lagrange=lam, zl=np.pad(info["mult_x_L"], (0, nx)),
                        zu=np.pad(info["mult_x_U"], (0, nx)))
    U = np.vstack((np.eye(1, rank), x.reshape(nx, rank, order="F")))
    return U, lower, fopt, history
