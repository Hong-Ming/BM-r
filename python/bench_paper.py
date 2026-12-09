"""Paper verification counts and margin tightness on correctly classified MNIST images."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from contextlib import nullcontext
from multiprocessing import get_context
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

import bmr
from bmr import ipopt_common
from bmr.mnist import load_dataset, load_model
from bmr.presets import BM_PRESETS, DEFAULT_FALLBACK, DEFAULT_PRESET, solver_options
from bmr.utils import get_arguments, get_bound_l2, get_bound_linf, submit_single_threaded


RADII = {
    "l2": {"ADV": (1., 1.3, 1.5), "LPD": (1., 1.3, 1.5), "NOR": (.3, .5, .7)},
    "linf": {"ADV": (.10, .13, .15), "LPD": (.10, .13, .15), "NOR": (.02, .03, .05)},
}


def attacks(W, b, image, label, radius, norm, seeds, protocol="repository"):
    """Run nine independent targeted attacks in a matrix batch.

    Batch the active targets into matrix products. Each target keeps its own
    best iterate, momentum, and 101-step stagnation counter.
    """
    targets = (label + np.arange(1, 10)) % 10
    cost = W[-1][label] - W[-1][targets]
    offset = b[-1][label] - b[-1][targets]
    image = image[None, :]
    lo, hi = 0., 1.
    lr = .001
    if norm == "linf":
        lo, hi = np.maximum(0., image-radius), np.minimum(1., image+radius)
        lr = .01

    def project(x):
        x = np.clip(x, lo, hi)
        if norm == "l2":
            delta = x-image
            distance = np.linalg.norm(delta, axis=1, keepdims=True)
            if radius == 0:
                return np.broadcast_to(image, x.shape).copy()
            x = image + delta*(radius/np.maximum(distance, radius))
        return x

    def forward(x, masks=None):
        for w, bias in zip(W[:-1], b[:-1]):
            x = np.maximum(x @ w.T + bias, 0.)
            if masks is not None:
                masks.append(x > 0)
        return x

    noise = np.stack([np.random.default_rng(seed).normal(size=image.size) for seed in seeds])
    x = project(image+noise)
    velocity = np.zeros_like(x)
    best, margins = x.copy(), np.full(9, np.inf)
    stale = np.zeros(9, dtype=int)
    active = np.arange(9)
    fast = protocol == "fast"
    for _ in range(40 if fast else 10000):
        masks = []
        forward(x if fast else x + .9*velocity, masks)
        grad = cost[active]
        for w, mask in zip(reversed(W[:-1]), reversed(masks)):
            grad = (grad*mask) @ w
        if fast:
            if norm == "linf":
                direction = np.sign(grad)
            else:
                lengths = np.linalg.norm(grad, axis=1, keepdims=True)
                direction = grad / np.maximum(lengths, np.finfo(float).tiny)
            x = project(x-(radius/8)*direction)
        else:
            velocity = .9*velocity-lr*grad
            x = project(x+velocity)
        values = np.einsum("ij,ij->i", forward(x), cost[active]) + offset[active]
        improved = values < margins[active]
        winners = active[improved]
        best[winners] = x[improved]
        margins[winners] = values[improved]
        stale[active] += 1
        stale[winners] = 0
        keep = stale[active] <= 100
        if not keep.all():
            active, x, velocity = active[keep], x[keep], velocity[keep]
            if not len(active):
                break
    return best, margins


def activations(W, b, x):
    layers = [x]
    for w, bias in zip(W[:-1], b[:-1]):
        layers.append(np.maximum(w @ layers[-1]+bias, 0))
    return np.concatenate(layers)


def finite(value):
    return float(value) if np.isfinite(value) else None


def solve_class(solver, W, b, image, label, offset, radius, params):
    start = perf_counter()
    w, bias, cost, x, p = get_arguments(W, b, image[:, None], [label], 0, offset)
    diag_prefix = params.pop("DiagPrefix", None)
    if diag_prefix:  # optional per-solve IPOPT logs (print_level 5) via the existing DIAG mechanism
        ipopt_common.DIAG = dict(rows=[], solve=0, t0=perf_counter(), prefix=diag_prefix)
    try:
        _, lb, fopt, history = solver(w, bias, cost, x, radius, p | params)
    finally:
        ipopt_common.DIAG = None
    iterations = [int(h["iter"]) for h in history]
    return dict(wall_s=perf_counter()-start, status=int(fopt["status"]), bm=finite(fopt["bm"]), lb=finite(lb),
                epsilon_feas=finite(fopt["epsilon_feas"]), epsilon_gap=finite(fopt["epsilon_gap"]),
                fallback_ran=fopt["fallback_ran"], fallback_preset=fopt["fallback_preset"],
                selected_attempt=fopt["selected_attempt"],
                attempts=[dict(a, lb=finite(a["lb"]), epsilon_feas=finite(a["epsilon_feas"]))
                          for a in fopt["attempts"]],
                ranks=[int(h["r"]) for h in history], iters=iterations, total_iters=sum(iterations))


def successful(row):
    return row["status"] in (0, 1) and all(row[k] is not None for k in ("bm", "lb", "epsilon_feas", "epsilon_gap"))


def _solve_task(task):
    return solve_class(*task)


def class_results(tasks, workers, early_stop):
    """Finish every launched solve. With early stopping, skip subsequent batches."""
    width = min(workers, len(tasks))
    executor = ProcessPoolExecutor(width, mp_context=get_context("spawn")) if width > 1 else nullcontext()
    with executor as pool:
        for first in range(0, len(tasks), width):
            batch = tasks[first:first+width]
            if pool is None:
                results = [_solve_task(batch[0])]
            else:
                futures = submit_single_threaded(pool, _solve_task, batch)
                results = [future.result() for future in futures]
            yield from results
            if early_stop and any(not successful(r) or r["lb"] <= 0 for r in results):
                break


def run_image(item, *, W, b, radius, norm, args, model="network"):
    start = perf_counter()
    i, image, label = item
    label = int(label)
    seeds = [args.seed + 9*i + j for j in range(1, 10)]
    points, margins = attacks(W, b, image, label, radius, norm, seeds, args.pgd_protocol)
    pgd_wall = perf_counter()-start
    if not np.all(np.isfinite(margins)):
        raise ValueError(f"Nonfinite PGD margin on image {i}")
    attacked = bool(min(margins) < 0)
    rows = [dict(certify=j, target=(label+j)%10, pgd=float(margins[j-1]))
            for j in range(1, 10)]
    if args.mode in ("bm", "bm_full"):
        for row in rows:
            row.update(wall_s=None, status=None, bm=None, lb=None, epsilon_feas=None, epsilon_gap=None,
                       ranks=[], iters=[], total_iters=0, fallback_ran=False,
                       fallback_preset=args.fallback_preset or "", selected_attempt=None, attempts=[])
    status = "not_robust" if attacked else "unknown"
    tight = args.mode == "tightness"
    if tight or (args.mode != "pgd" and not (attacked and args.skip_attacked)):
        methods = ("bm", "bm_full") if tight else (args.mode,)
        for method in methods:
            bounds = {}
            if method == "bm_full":
                fn = get_bound_l2 if norm == "l2" else get_bound_linf
                ub, lb = fn(W[:-1], b[:-1], image, radius, do_print=False, workers=args.workers,
                            ipopt_options=args.ipopt_options, seed=seeds[0], preset=args.preset)
                bounds.update(UB=ub, LB=lb)
            certified = len(args.certify) == 9
            solver = getattr(bmr, method+"_"+norm)
            tasks = []
            for offset in args.certify:
                j = offset-1
                p = dict(bounds, Preset=args.preset, Display=False, Seed=seeds[j], IpoptOptions=args.ipopt_options,
                         FallbackPreset=args.fallback_preset, WarmStartDuals=args.warm_start_duals,
                         InitU0=activations(W, b, points[j]))
                if args.diag_prefix:
                    p["DiagPrefix"] = f"{args.diag_prefix}_{model}_{norm}_{radius}_{method}_img{i}_offset{offset}"
                tasks.append((solver, W, b, image, label, offset, radius, p))
            results = class_results(tasks, args.class_workers, not tight and not args.no_early_stop)
            for result, offset in zip(results, args.certify):
                row = rows[offset-1]
                if tight:
                    row[method] = result
                else:
                    row.update(result)
                if not successful(result) or result["lb"] <= 0:
                    certified = False
            if certified and not attacked:
                status = "robust"
    return dict(image_id=i, label=label, pgd_wall_s=pgd_wall, wall_s=perf_counter()-start, status=status, classes=rows)


def summarize(images, tight):
    counts = {key: sum(im["status"] == key for im in images)
              for key in ("robust", "not_robust", "unknown")}
    summary = dict(counts, pgd_ub=len(images)-counts["not_robust"],
                   mean_wall_s=float(np.mean([im["wall_s"] for im in images])))
    if tight:
        rows = [row for im in images for row in im["classes"]]
        summary["mean_pgd"] = float(np.mean([r["pgd"] for r in rows]))
        for method in ("bm", "bm_full"):
            solved = [r[method]["lb"] for r in rows if method in r and successful(r[method])]
            summary[method+"_successful_classes"] = len(solved)
            summary["mean_"+method+"_lb"] = float(np.mean(solved)) if len(solved) == len(rows) else None
    return summary


def image_results(run, items, count, args):
    if args.workers > 1 and args.mode in ("pgd", "bm"):
        with ProcessPoolExecutor(args.workers) as pool:
            chunk = max(1, min(16, count//(4*args.workers))) if args.mode == "pgd" else 1
            yield from pool.map(run, items, chunksize=chunk)
    else:
        yield from map(run, items)


def run_setting(W, b, X, y, model, norm, radius, args, report):
    count = min(args.max_images, len(y)-args.first_image)
    if count < 1:
        raise ValueError("first image outside correctly classified subset")
    start = perf_counter()
    items = ((i, X[:, i], y[i]) for i in range(args.first_image, args.first_image+count))
    run = partial(run_image, model=model, W=W, b=b, radius=radius, norm=norm, args=args)
    images = []
    setting = dict(model=model+"-MNIST", norm=norm, radius=radius, images=images)
    report["settings"].append(setting)
    last_save = start
    for image in image_results(run, items, count, args):
        images.append(image)
        complete = len(images) == count
        now = perf_counter()
        # Long BM jobs can take hours before a whole table row is available.
        if complete or (args.mode != "pgd" and (len(images) == 1 or now-last_save >= 300)):
            summary = summarize(images, args.mode == "tightness")
            setting.update(summary, complete=complete, wall_s=now-start)
            tmp = args.out.with_suffix(args.out.suffix+".tmp")
            tmp.write_text(json.dumps(report, allow_nan=False)+"\n")
            tmp.replace(args.out)
            print(model, norm, radius, f"{len(images)}/{count}", summary, file=sys.stderr, flush=True)
            last_save = now


def model_names(values):
    return [v.upper().removesuffix("-MNIST") for value in values for v in value.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("pgd", "bm", "bm_full", "tightness"), default="pgd")
    p.add_argument("--pgd-protocol", choices=("repository", "fast"), help="default fast (40 steps) for PGD-only, repository Nesterov PGD otherwise")
    p.add_argument("--models", nargs="+", default=list(RADII["l2"]))
    p.add_argument("--radii", nargs="+", help="override each selected model's grid (spaces or commas)")
    p.add_argument("--norm", choices=("l2", "linf", "both"), default="both")
    p.add_argument("--max-images", type=int, help="default 1000, or 10 for tightness")
    p.add_argument("--workers", type=int, default=1, help="image workers for PGD/BM or bound workers for BM-Full")
    p.add_argument("--ipopt-options", type=json.loads, default={}, help="JSON object of IPOPT overrides (BM and neuron-bound solves)")
    p.add_argument("--warm-start-duals", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--early-stop", action=argparse.BooleanOptionalAction, default=False,
                   help="skip later batches after a failed certificate")
    p.add_argument("--skip-attacked", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--class-workers", type=int, default=9, help="BM processes per image (1 for serial)")
    p.add_argument("--certify", type=int, nargs="+", default=list(range(1, 10)), help="BM target offsets")
    p.add_argument("--first-image", type=int, default=0, help="zero-based correctly classified image index")
    p.add_argument("--preset", choices=BM_PRESETS, default=DEFAULT_PRESET)
    p.add_argument("--fallback-preset", choices=(*BM_PRESETS, "none"), default=DEFAULT_FALLBACK,
                   help="retry from the initial factors if the certificate stalls at the rank cap")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--diag-prefix", help="write IPOPT logs with this prefix, one file per target, method and rank solve")
    p.add_argument("--out", type=Path, default=Path("results.json"))
    args = p.parse_args()
    if not 1 <= args.class_workers <= 9 or args.first_image < 0:
        p.error("class-workers must be 1..9 and first-image nonnegative")
    if len(set(args.certify)) != len(args.certify) or not set(args.certify) <= set(range(1, 10)):
        p.error("certify offsets must be distinct and in 1..9")
    if args.mode == "bm" and args.workers > 1 and args.class_workers > 1:
        p.error("choose image-level or class-level parallelism")
    if args.mode == "tightness":
        if len(args.certify) != 9:
            p.error("tightness averages require all nine targets")
        args.skip_attacked = args.early_stop = False
    args.no_early_stop = not args.early_stop
    if args.pgd_protocol is None:
        args.pgd_protocol = "fast" if args.mode == "pgd" else "repository"
    args.models = model_names(args.models)
    if args.max_images is None:
        args.max_images = 10 if args.mode == "tightness" else 1000
    if args.max_images < 1 or args.workers < 1 or args.seed < 0:
        p.error("image and worker counts must be positive and seed nonnegative")
    if not isinstance(args.ipopt_options, dict) or not set(args.models) <= RADII["l2"].keys():
        p.error("expected an IPOPT options object and models ADV, LPD or NOR")
    args.ipopt_options, args.warm_start_duals = solver_options(args.preset, args.ipopt_options, args.warm_start_duals)
    if args.fallback_preset == "none":
        args.fallback_preset = None
    if args.radii:
        try:
            args.radii = [float(r) for group in args.radii for r in group.split(",")]
        except ValueError:
            p.error("radii must be numbers")
        if any(not np.isfinite(r) or r < 0 for r in args.radii):
            p.error("radii must be finite and nonnegative")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(config={k: v for k, v in vars(args).items() if k != "out"}, settings=[])
    for model in args.models:
        W, b = load_model(model+"-MNIST")
        X, y = load_dataset(W, b)
        for norm in RADII if args.norm == "both" else (args.norm,):
            for radius in args.radii or RADII[norm][model]:
                run_setting(W, b, X, y, model, norm, radius, args, report)


if __name__ == "__main__":
    main()
