"""Input preparation, projected attacks, LP relaxations and neuron bounds."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from threading import Lock
import os

import numpy as np

from ._relaxation import build_model
from .ipopt_common import default_ipopt_options
from .presets import BM_PRESETS, DEFAULT_FALLBACK, DEFAULT_PRESET, solver_options


def check_inputs(weight, bias, cost, image, radius, params=None):
    weight = [np.asarray(w, dtype=float) for w in weight]
    bias = [np.asarray(b, dtype=float).ravel(order="F") for b in bias]
    image, cost = [np.asarray(v, dtype=float).ravel(order="F") for v in (image, cost)]
    ell, n = len(weight), [len(b) for b in bias]
    if len(n) != ell or any(w.shape != (size, prev) for w, size, prev in
                            zip(weight, n, [len(image)]+n)):
        raise ValueError("Incompatible layer and bias sizes")
    if cost.size != (n[-1] if n else image.size):
        raise ValueError("Cost must match the final layer")
    if np.ndim(radius) or not np.isfinite(radius) or radius < 0:
        raise ValueError("Radius must be a nonnegative scalar")
    nx = len(image)+sum(n)
    p = dict(Offset=0., UB=np.full(nx, np.inf), LB=np.full(nx, -np.inf),
             Debug=False, Display=True, MaxIterations=None, Seed=None,
             InitU0=None, InitV0=None, StartSearchRank=ell+1, MaxSearchRank=ell+6,
             Preset=DEFAULT_PRESET, IpoptOptions={}, LiftIpoptOptions={},
             WarmStartDuals=None, FallbackPreset=DEFAULT_FALLBACK)
    names = {name.lower(): name for name in p}
    for key, value in (params or {}).items():
        name = names.get(key.replace("_", "").lower())
        if name is None:
            raise ValueError(f"Unknown parameter {key}")
        p[name] = value
    if p["FallbackPreset"] is not None and (
            not isinstance(p["FallbackPreset"], str) or p["FallbackPreset"] not in BM_PRESETS):
        raise ValueError(f"Unknown fallback preset {p['FallbackPreset']!r}")
    for key in ("IpoptOptions", "LiftIpoptOptions"):
        if not isinstance(p[key], dict):
            raise ValueError(f"{key} must be a dictionary")
    p["IpoptOptions"], p["WarmStartDuals"] = solver_options(p["Preset"], p["IpoptOptions"], p["WarmStartDuals"])
    p["LiftIpoptOptions"] = BM_PRESETS[p["Preset"]].get("LiftIpoptOptions", {}) | p["LiftIpoptOptions"]
    for key in ("Debug", "Display", "WarmStartDuals"):
        if not isinstance(p[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be boolean")
    if np.size(p["Offset"]) != 1:
        raise ValueError("Offset must be scalar")
    p["Offset"] = float(np.asarray(p["Offset"]).item())
    for name in ("LB", "UB", "InitU0"):
        if p[name] is not None:
            p[name] = np.asarray(p[name], dtype=float).ravel(order="F")
            if p[name].size != nx:
                raise ValueError(f"{name} must have {nx} entries")
    rank = p["StartSearchRank"]
    if not 1 <= rank <= p["MaxSearchRank"] or any(
            not isinstance(p[key], (int, np.integer)) for key in ("StartSearchRank", "MaxSearchRank")):
        raise ValueError("Invalid rank interval")
    if p["InitV0"] is not None:
        p["InitV0"] = np.asarray(p["InitV0"], dtype=float)
        if p["InitV0"].shape != (nx, rank-1):
            raise ValueError("InitV0 must have shape (nx, StartSearchRank-1)")
    return weight, bias, cost, image, float(radius), p, ell, n


def get_arguments(W, b, X, y, image_id, certify=1, one_based=False):
    i = image_id-int(one_based)
    if not 0 <= i < X.shape[1]:
        raise IndexError("image_id outside dataset")
    label = int(np.asarray(y).ravel()[i])
    output_bias = np.asarray(b[-1]).ravel()
    other = (label+certify) % 10
    image = X[:, i]
    nu = sum(map(len, b[:-1]))
    p = dict(Offset=output_bias[label]-output_bias[other], Debug=False,
             UB=np.r_[np.ones(len(image)), np.full(nu, np.inf)],
             LB=np.r_[np.zeros(len(image)), np.full(nu, -np.inf)])
    return W[:-1], b[:-1], W[-1][label]-W[-1][other], image, p


def _pgd(w, b, c, image, radius, p, norm, rng):
    low, high = p["LB"][:image.size], p["UB"][:image.size]
    if norm == "linf":
        low, high = np.maximum(low, image-radius), np.minimum(high, image+radius)
    lr = 0.001 if norm == "l2" else 0.01

    def project(x):
        x = np.clip(x, low, high)
        if norm == "l2":
            delta = x-image
            distance = np.linalg.norm(delta)
            if distance > radius:
                return image + delta*(radius/distance)
        return x

    def forward(x, gradient=False):
        masks = []
        for layer, bias in zip(w, b):
            x = np.maximum(layer @ x + bias, 0)
            if gradient:
                masks.append(x > 0)
        if not gradient:
            return c @ x + p["Offset"]
        grad = c
        for layer, mask in zip(reversed(w), reversed(masks)):
            grad = layer.T @ (mask*grad)
        return grad

    if p["Debug"]:
        probe = np.random.default_rng(0)
        errors = []
        for _ in range(100):
            x, d = probe.normal(size=(2, image.size))
            fd = (forward(x+1e-6*d)-forward(x-1e-6*d))/2e-6
            errors.append(abs(fd-forward(x, True) @ d))
        print("PGD maximum gradient error", max(errors))
    x = project(image+rng.normal(size=image.size))
    velocity = np.zeros_like(x)
    best, fbest, stale = x, np.inf, 0
    history = []
    for _ in range(10000):
        velocity = 0.9*velocity - lr*forward(x+0.9*velocity, True)
        x = project(x+velocity)
        if p["Debug"]:
            order = 2 if norm == "l2" else np.inf
            if (np.linalg.norm(x-image, ord=order) > radius+1e-6
                    or np.any(x < low-1e-6) or np.any(x > high+1e-6)):
                raise ValueError("PGD projection violates the input bounds")
        obj = forward(x)
        history.append(obj)
        if obj < fbest:
            best, fbest, stale = x, obj, 0
        else:
            stale += 1
            if stale > 100:
                break
    if p["Display"]:
        print(f"PGD objective {fbest:.12g} after {len(history)} iterations")
    return best, fbest, dict(pgd=np.asarray(history), iter=len(history))


def pgd_l2(weight, bias, cost, image, radius, params=None):
    *args, p, _, _ = check_inputs(weight, bias, cost, image, radius, params)
    return _pgd(*args, p, "l2", np.random.default_rng(p["Seed"]))


def pgd_linf(weight, bias, cost, image, radius, params=None):
    *args, p, _, _ = check_inputs(weight, bias, cost, image, radius, params)
    return _pgd(*args, p, "linf", np.random.default_rng(p["Seed"]))


def initial_activations(w, b, c, image, radius, p, norm, rng):
    if p["InitU0"] is not None:
        u = p["InitU0"]
    elif w:
        quiet = dict(p, Display=False, Debug=False)
        x, _, _ = _pgd(w, b, c, image, radius, quiet, norm, rng)
        layers = [x]
        for layer, bias in zip(w, b):
            layers.append(np.maximum(layer @ layers[-1]+bias, 0))
        u = np.concatenate(layers)
    else:
        u = image
    return u, c @ u[-len(c):] + p["Offset"]


def _lp(weight, bias, cost, image, radius, params, norm):
    *args, p, _, _ = check_inputs(weight, bias, cost, image, radius, params)
    model = build_model(*args, p, norm, True, True, 1)
    x0, pgd = initial_activations(*args, p, norm, np.random.default_rng(p["Seed"]))
    limit = 10000 if p["MaxIterations"] is None else p["MaxIterations"]
    options = default_ipopt_options(limit, p["Display"], p["IpoptOptions"])
    x, f, info, hist = model.solve(x0, options, p["Debug"])
    if p["Display"]:
        model.report_kkt(x, info["mult_g"])
        print(f"PGD objective {pgd:.12g}, LP objective {f:.12g}")
    return x, f, dict(lp=hist, iter=max(0, len(hist)-1), status=info["status"])


def lp_full_l2(weight, bias, cost, image, radius, params=None):
    return _lp(weight, bias, cost, image, radius, params, "l2")


def lp_full_linf(weight, bias, cost, image, radius, params=None):
    return _lp(weight, bias, cost, image, radius, params, "linf")


def _bound_batch(task):
    W, b, image, radius, p, norm, rows = task
    result = []
    for row in rows:
        pair = []
        for cost in (-row, row):
            _, value, info = _lp(W, b, cost, image, radius, p, norm)
            if info["status"] not in (0, 1) or not np.isfinite(value):
                raise RuntimeError(f"Invalid neuron bound {value}, IPOPT status {info['status']}")
            pair.append(value)
        result.append(pair)
    return result


_spawn_lock = Lock()


def submit_single_threaded(pool, fn, tasks):
    # Spawned processes import BLAS before executor initializers run. Set these
    # only while submitting work that may launch new workers.
    keys = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS")
    with _spawn_lock:
        previous = {key: os.environ.get(key) for key in keys}
        try:
            os.environ.update(dict.fromkeys(keys, "1"))
            return [pool.submit(fn, task) for task in tasks]
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _bounds(W, b, image, radius, do_print, workers, norm, ipopt_options, seed, preset):
    if workers < 1:
        raise ValueError("workers must be positive")
    image = np.asarray(image, dtype=float).ravel(order="F")
    b = [np.asarray(bias, dtype=float).ravel() for bias in b]
    p = dict(Display=False, LB=np.zeros(len(image)), UB=np.ones(len(image)),
             Preset=preset, IpoptOptions=ipopt_options or {}, Seed=seed)
    pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else None
    try:
        for k, (weight, bias) in enumerate(zip(W, b)):
            chunks = np.array_split(weight, min(workers, len(weight)))
            tasks = [(W[:k], b[:k], image, radius, p, norm, rows) for rows in chunks]
            if pool:
                batches = [future.result() for future in submit_single_threaded(pool, _bound_batch, tasks)]
            else:
                batches = list(map(_bound_batch, tasks))
            upper, lower = np.concatenate(batches).T
            p["UB"] = np.r_[p["UB"], bias-upper]
            p["LB"] = np.r_[p["LB"], bias+lower]
            if do_print:
                print(f"Layer {k+1}, bounded {len(bias)} neurons")
    finally:
        if pool:
            pool.shutdown()
    return p["UB"], p["LB"]


def get_bound_l2(W, b, image, radius, do_print=True, workers=10, *, ipopt_options=None, seed=None, preset=DEFAULT_PRESET):
    return _bounds(W, b, image, radius, do_print, workers, "l2", ipopt_options, seed, preset)


def get_bound_linf(W, b, image, radius, do_print=True, workers=10, *, ipopt_options=None, seed=None, preset=DEFAULT_PRESET):
    return _bounds(W, b, image, radius, do_print, workers, "linf", ipopt_options, seed, preset)


def _plot(image, adv, label, attacked):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 6.4))
    side = int(np.sqrt(image.size))
    for i, (x, title, caption) in enumerate(zip(
            (image, adv, adv-image), ("Original Image", "Adversarial Attack", "Difference"),
            (f"Predict Number: {label}", f"Predict Number: {attacked}",
             f"Distance: {np.linalg.norm(adv-image):f}"))):
        ax = fig.add_subplot(2, 3, i+1)
        ax.imshow(x.reshape(side, side, order="F"), cmap="gray")
        ax.set(title=title, xlabel=caption, xticks=[], yticks=[])
    ax = fig.add_subplot(2, 1, 2, title="Objective Value", xlabel="Iterations")
    ax.grid()
    return fig, ax


def plotbm(image, image_adv, class_pre, class_adv, fval, fopt):
    fig, ax = _plot(image, image_adv, class_pre, class_adv)
    base = 0
    for step in fval:
        ax.plot(base+np.arange(len(step["bm"])), step["bm"], color="#13294B")
        ax.axvline(base, color="#8C1515", linestyle="--")
        ax.text(base, 1, f"r={step['r']}", transform=ax.get_xaxis_transform(), va="top")
        base += step["iter"]
    return fig


def plotpgd(image, image_adv, class_true, class_adv, fval, fopt):
    fig, ax = _plot(image, image_adv, class_true, class_adv)
    vals = fval["pgd"]
    ax.plot(1+np.arange(len(vals)), vals, label="PGD", color="#DD3403")
    best = np.flatnonzero(vals == fopt)
    ax.plot(1+best, vals[best], "x", label="Optimal", color="#8C1515")
    ax.legend()
    return fig
