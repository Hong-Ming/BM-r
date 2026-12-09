"""Sparse quadratic relaxations in factor coordinates.

Each ball/interval row sums squared distances over its assigned coordinates.
Each complementarity row is the dot product post · (post - pre) over rank.
"""
import numpy as np
from scipy import sparse

from .ipopt_common import solve_ipopt, debug_grad


class Relaxation:
    def __init__(self, rank, c, offset, linear, cl, cu, coords, groups, center,
                 radius, W, bias, post):
        self.nx = len(c)
        self.nvar = rank * self.nx
        self.rank = rank
        self.c, self.offset = c, offset
        self.grad = np.pad(c, (0, self.nvar-self.nx))
        self.linear = linear.tocsr()
        self.coords, self.groups = coords, groups
        self.center, self.radius = center, radius
        self.W, self.bias, self.post = W.tocsr(), bias, post
        self.ng, self.nl = len(radius), len(cl)
        self.cl = np.r_[cl, np.full(self.ng, -np.inf), np.zeros(len(post))]
        self.cu = np.r_[cu, np.zeros(self.ng+len(post))]
        self.linear.eliminate_zeros()
        self.W.eliminate_zeros()
        a, w = self.linear.tocoo(), self.W.tocoo()
        self.a, self.w, self.wrow = a.data, w.data, w.row
        # Values for each factor column follow the same three disjoint blocks.
        jrow = np.r_[groups+self.nl, w.row+self.nl+self.ng,
                     np.arange(len(post))+self.nl+self.ng]
        jcol = np.r_[coords, w.col, post]
        shift = self.nx*np.arange(rank)[:, None]
        self.jac_struct = (np.r_[a.row, np.tile(jrow, rank)],
                           np.r_[a.col, (jcol+shift).ravel()])
        self.diag = np.union1d(coords, post)
        self.hess_struct = ((np.r_[self.diag, post[w.row]]+shift).ravel(),
                            (np.r_[self.diag, w.col]+shift).ravel())

    def objective(self, x):
        return self.c @ x[:self.nx] + self.offset

    def gradient(self, x):
        return self.grad

    def _terms(self, x):
        U = x.reshape(self.nx, self.rank, order="F")
        err = U[self.coords].copy()
        err[:, 0] -= self.center
        pre = self.W @ U
        pre[:, 0] += self.bias
        return U, err, pre, U[self.post]

    def constraints(self, x):
        U, err, pre, post = self._terms(x)
        g = np.bincount(self.groups, (err*err).sum(axis=1), minlength=self.ng)
        return np.r_[self.linear @ U[:, 0], g-self.radius**2,
                     (post*(post-pre)).sum(axis=1)]

    def jacobian(self, x):
        _, err, pre, post = self._terms(x)
        blocks = np.vstack((2*err, -self.w[:, None]*post[self.wrow], 2*post-pre))
        return np.r_[self.a, blocks.ravel(order="F")]

    def _multipliers(self, lam):
        h = lam[self.nl+self.ng:]
        diag = np.zeros(self.nx)
        diag[self.coords] = lam[self.nl+self.groups]
        diag[self.post] += h
        return h, diag

    def hessian(self, x, lam, obj_factor):
        h, diag = self._multipliers(lam)
        return np.tile(np.r_[2*diag[self.diag], -self.w*h[self.wrow]], self.rank)

    def curvature_mv(self, lam, v):
        """Product of one symmetric Hessian block by a vector or matrix."""
        h, diag = self._multipliers(lam)
        v = v.reshape(self.nx, -1)
        out = 2*diag[:, None]*v - self.W.T @ (h[:, None]*v[self.post])
        out[self.post] -= h[:, None]*(self.W @ v)
        return out

    def slack(self, x, lam):
        # jacobian at zero contains exactly the affine terms in G.
        u = x[:self.nx]
        s = self.c + self.linear.T @ lam[:self.nl]
        s[self.coords] -= 2*self.center*lam[self.nl+self.groups]
        s[self.post] -= self.bias*lam[self.nl+self.ng:]
        s *= 0.5
        s0 = -s @ u

        def mv(v):
            v = np.asarray(v).ravel()
            return np.r_[s0*v[0]+s @ v[1:],
                         s*v[0]+0.5*self.curvature_mv(lam, v[1:]).ravel()]

        def dense():
            count = len(self.hess_struct[0]) // self.rank
            ij = tuple(indices[:count] for indices in self.hess_struct)
            H = sparse.coo_matrix((self.hessian(x, lam, 1)[:count], ij),
                                  shape=(self.nx, self.nx)).toarray()
            return np.block([[np.array([[s0]]), s[None, :]],
                             [s[:, None], 0.5*(H+H.T-np.diag(H.diagonal()))]])
        return s0, mv, dense

    def report_kkt(self, x, lam):
        # With upper bounds y = lambda_ineq. In the certificate z = -lambda_eq.
        eq = self.cl == self.cu
        upper = ~eq & np.isfinite(self.cu)
        y, z = lam[upper], -lam[eq]
        jac = sparse.csr_matrix((self.jacobian(x), self.jac_struct),
                                shape=(len(lam), self.nvar))
        stationarity = self.grad + jac[upper].T @ y - jac[eq].T @ z
        residual = self.constraints(x) - self.cu
        print(f"Max stationarity residual {np.max(np.abs(stationarity)):.3g}, "
              f"equality residual {np.max(np.abs(residual[eq]), initial=0):.3g}, "
              f"complementarity {np.max(np.abs(residual[upper]*y), initial=0):.3g}")

    def solve(self, x, options, debug=False, warm=None):
        if debug:
            print(debug_grad(self))
        inf = np.full(self.nvar, np.inf)
        return solve_ipopt(x, -inf, inf, self.cl, self.cu, self.objective,
                           self.gradient, self.constraints, self.jacobian,
                           self.jac_struct, self.hessian, self.hess_struct,
                           options, warm, constant_linear=self.ng == len(self.post) == 0)


def build_model(weight, bias, cost, image, radius, p, norm, full, lp, rank):
    ni = len(image)
    nu = sum(map(len, bias))
    nx = ni+nu
    img, sel = np.arange(ni), np.arange(ni, nx)
    I = sparse.eye(nx, format="csr")
    W = sparse.hstack((sparse.block_diag(weight), sparse.csr_matrix((nu, len(cost)))),
                      format="csr") if weight else sparse.csr_matrix((0, nx))
    W.eliminate_zeros()
    S, post = I[sel], sel
    b = np.concatenate(bias) if bias else np.empty(0)
    c = np.r_[np.zeros(nx-len(cost)), cost]
    lo, hi = p["LB"], p["UB"]
    imlo, imhi = lo[img], hi[img]
    if norm == "linf":
        imlo, imhi = np.maximum(imlo, image-radius), np.minimum(imhi, image+radius)
    empty = np.empty(0, dtype=int)
    if lp:
        active, inactive = lo[sel] >= 0, hi[sel] <= 0
        k = ~(active | inactive)
        lower, upper = lo[sel][k], hi[sel][k]
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
            raise ValueError("Uncertain LP neurons require finite preactivation bounds")
        sigma = upper / (upper-lower)
        box = np.r_[image-radius < imlo, image+radius > imhi]
        if norm == "linf":
            box[:] = True
        A = sparse.vstack((sparse.vstack((-I[img], I[img]), format="csr")[box],
                           W[k]-S[k], -S[k], S[k]-W[k].multiply(sigma[:, None])))
        rhs = np.r_[np.r_[-imlo, imhi][box], -b[k], np.zeros(k.sum()),
                    sigma*(b[k]-lo[sel][k])]
        B = sparse.vstack((S[active]-W[active], S[inactive]))
        d = np.r_[b[active], np.zeros(inactive.sum())]
        linear = sparse.vstack((A, B))
        cl, cu = np.r_[np.full(len(rhs), -np.inf), d], np.r_[rhs, d]
        W, b, post = W[:0], b[:0], empty
    else:
        if full:
            k = hi[sel] > 0
            W, S, b, post = W[k], S[k], b[k], sel[k]
        blocks, bounds = [W-S], [-b]
        if norm == "l2":
            blocks[:0] = [I[img], -I[img]]
            bounds[:0] = [imhi, -imlo]
        if not full:
            blocks.append(-S)
            bounds.append(np.zeros(len(b)))
        linear, cu = sparse.vstack(blocks), np.concatenate(bounds)
        cl = np.full(len(cu), -np.inf)

    if norm == "l2":
        coords, groups = img, np.zeros(ni, dtype=int)
        center, widths = image, np.array([radius])
    elif lp:
        coords, groups, center, widths = empty, empty, np.empty(0), np.empty(0)
    else:
        coords, groups = img, img
        center, widths = (imhi+imlo)/2, (imhi-imlo)/2
    if full and not lp:
        lower, upper = np.maximum(lo[sel], 0), np.maximum(hi[sel], 0)
        groups = np.r_[groups, len(widths)+np.arange(nu)]
        coords = np.r_[coords, sel]
        center = np.r_[center, (lower+upper)/2]
        widths = np.r_[widths, (upper-lower)/2]
    if not (np.isfinite(widths).all() and np.isfinite(center).all()
            and np.isfinite(linear.data).all() and not np.isnan(cu).any()):
        raise ValueError("Full relaxation requires finite preactivation bounds; use get_bound_"+norm)
    return Relaxation(rank, c, p["Offset"], linear, cl, cu, coords, groups,
                      center, widths, W, b, post)
