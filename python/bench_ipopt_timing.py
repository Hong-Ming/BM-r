"""Time the BM staircase with identical initial factors across IPOPT presets."""
import argparse
import json
import os
import re
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

from bmr import bm_l2, bm_linf
from bmr import ipopt_common
from bmr.mnist import load_dataset, load_model
from bmr.presets import BM_PRESETS, MONOTONE
from bmr.utils import get_arguments, initial_activations

PRESETS = {
    "default": BM_PRESETS["default"],
    "monotone": {"IpoptOptions": {"mu_strategy": "monotone"}},
    "monotone_mu1e3": {"IpoptOptions": MONOTONE},
    "mehrotra": {"IpoptOptions": {"mehrotra_algorithm": "yes", "mu_strategy": "adaptive"}},
    "warm_tight": {
        "WarmStartDuals": True, "IpoptOptions": MONOTONE,
        "LiftIpoptOptions": {"mu_init": 1e-6, "warm_start_init_point": "yes",
                             "warm_start_bound_push": 1e-9, "warm_start_mult_bound_push": 1e-9,
                             "warm_start_slack_bound_push": 1e-9}},
    "noscale_monotone": {"IpoptOptions": dict(MONOTONE, nlp_scaling_method="none")},
    "absolute_tol_1e-3": {"IpoptOptions": {"tol": 1e-3, "dual_inf_tol": 1e-3,
                                    "constr_viol_tol": 1e-3, "compl_inf_tol": 1e-3}},
    "adaptive_probing": {"IpoptOptions": {"mu_strategy": "adaptive", "mu_oracle": "probing"}},
    "adaptive_loqo": {"IpoptOptions": {"mu_strategy": "adaptive", "mu_oracle": "loqo"}},
    "accept_fast": {"IpoptOptions": dict(MONOTONE, tol=1e-5, acceptable_tol=1e-3, acceptable_iter=3)},
}
DEFAULT_PRESETS = tuple(PRESETS)
PRESETS.update(BM_PRESETS)

# image IDs and absolute target digits are zero-based. None means certify offset +1.
CASES = [("ADV", "l2", 1., 1, 3), ("ADV", "l2", 1., 0, None),
         ("LPD", "l2", 1.3, 0, 3), ("NOR", "l2", .5, 1, 8)]
LINF_CASE = ("ADV", "linf", .1, 0, None)


def parse_ipopt_log(path):
    """Final scaled/unscaled table and exit message of one IPOPT solve."""
    out = {}
    with open(path) as stream:
        text = stream.read()
    for key, label in (("dual_inf", "Dual infeasibility"), ("constr_viol", "Constraint violation"),
                       ("compl", "Complementarity"), ("overall", "Overall NLP error")):
        m = re.search(label + r"\.*:\s*(\S+)\s+(\S+)\s*$", text, re.M)
        if m:
            out[key] = [float(m.group(1)), float(m.group(2))]
    m = re.search(r"^EXIT: (.*)$", text, re.M)
    out["exit"] = m.group(1) if m else None
    return out


def case_tag(case):
    model, norm, radius, image_id, target = case
    return f"{model}_{norm}_rho{radius:g}_img{image_id}_cls{target}"


def run_case(case, network, presets, seed, outdir, state):
    model, norm, radius, image_id, target = case
    W, b, X, y = network
    label = int(y[image_id])
    certify = 1 if target is None else (target-label) % 10
    if certify == 0:
        raise ValueError("The target digit matches the correctly predicted digit")
    w, bias, c, image, p = get_arguments(W, b, X, y, image_id, certify)
    # Compare individual policies with the retry disabled.
    p.update(Seed=seed, Debug=False, Display=False, InitU0=None, Preset="default",
             WarmStartDuals=False, FallbackPreset=None)
    rng = np.random.default_rng(seed)
    u, _ = initial_activations(w, bias, c, image, radius, p, norm, rng)
    p.update(InitU0=u, InitV0=1e-10*rng.normal(size=(len(u), len(w))))
    solver = bm_l2 if norm == "l2" else bm_linf
    print(f"\n{model}-MNIST {norm} rho={radius:g} image={image_id} "
          f"true={label} target={(label+certify)%10} certify={certify}")
    fmt = "{:<18} {:>6} {:<15} {:<26} {:>9} {:>14} {:>14} {:>12} {:>12}"
    print(fmt.format("preset", "status", "ranks", "iters (by rank)", "wall_s", "bm", "lb", "eps_feas", "eps_gap"), flush=True)
    for name in presets:
        if os.path.exists(os.path.join(outdir, "STOP")) or state["cpu"] > state["cap"]:
            print(f"stopping before {case_tag(case)} {name}: STOP file or cap reached", flush=True)
            state["stopped"] = True
            return
        tag = f"{case_tag(case)}__{name}"
        diag = dict(rows=[], solve=0, t0=perf_counter(), prefix=os.path.join(outdir, tag))
        ipopt_common.DIAG = diag
        start = perf_counter()
        try:
            _, lb, fopt, hist = solver(w, bias, c, image, radius, p | PRESETS[name])
        except (ValueError, RuntimeError, FloatingPointError) as err:
            print(fmt.format(name, "error", "-", "-", f"{perf_counter()-start:.3f}", "-", "-", "-", "-"), flush=True)
            print(f"{name}: {err}", file=sys.stderr, flush=True)
            continue
        finally:
            ipopt_common.DIAG = None
        elapsed = perf_counter()-start
        state["cpu"] += elapsed
        rows = diag["rows"]
        finals = [parse_ipopt_log(f"{diag['prefix']}_solve{k}.ipopt.log")
                  for k in range(1, diag["solve"]+1)]
        with open(os.path.join(outdir, tag+".jsonl"), "w") as fh:
            for row in rows:
                fh.write(json.dumps(row)+"\n")
        summary = dict(case=list(case), preset=name, seed=seed, status=fopt["status"],
                       ranks=[h["r"] for h in hist], iters=[h["iter"] for h in hist],
                       wall_s=elapsed, bm=fopt["bm"], lb=lb, eps_feas=fopt["epsilon_feas"],
                       eps_gap=fopt["epsilon_gap"], final_tables=finals,
                       options={k: v for k, v in (PRESETS[name].get("IpoptOptions") or {}).items()})
        with open(os.path.join(outdir, tag+".summary.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
        ranks = ",".join(str(h["r"]) for h in hist)
        breakdown = ",".join(str(h["iter"]) for h in hist)
        iterations = f"{sum(h['iter'] for h in hist)} ({breakdown})"
        print(fmt.format(name, fopt["status"], ranks, iterations, f"{elapsed:.3f}",
                         f"{fopt['bm']:.8g}", f"{lb:.8g}", f"{fopt['epsilon_feas']:.4g}",
                         f"{fopt['epsilon_gap']:.4g}"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-linf", action="store_true")
    parser.add_argument("--presets", nargs="+", choices=PRESETS, default=DEFAULT_PRESETS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cases", nargs="+", help="substring filters on the case tag, e.g. NOR_l2")
    parser.add_argument("--outdir", default="diag_out")
    parser.add_argument("--cap-hours", type=float, default=1.0, help="total CPU cap across runs")
    args = parser.parse_args()
    cases = CASES + ([LINF_CASE] if args.include_linf else [])
    if args.cases:
        cases = [c for c in cases if any(f in case_tag(c) for f in args.cases)]
    os.makedirs(args.outdir, exist_ok=True)
    state = dict(cpu=0., cap=3600*args.cap_hours, stopped=False)
    networks = {}
    count = 1 + max(case[3] for case in cases)
    for case in cases:
        model = case[0]
        if model not in networks:
            W, b = load_model(model+"-MNIST")
            X, y = load_dataset(W, b)
            networks[model] = W, b, X[:, :count].copy(), y[:count].copy()
        run_case(case, networks[model], args.presets, args.seed, args.outdir, state)
        if state["stopped"]:
            break


if __name__ == "__main__":
    main()
