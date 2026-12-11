import argparse

from .mnist import load_model, load_dataset
from .presets import BM_PRESETS, DEFAULT_PRESET
from .utils import get_arguments, get_bound_l2, get_bound_linf


def run(solver, norm, full):
    parser = argparse.ArgumentParser(description=solver.__name__)
    parser.add_argument("--model", default="ADV-MNIST")
    parser.add_argument("--radius", type=float, default=1.0 if norm == "l2" else 0.1)
    parser.add_argument("--id", type=int, default=0)
    parser.add_argument("--certify", type=int, default=1)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--preset", choices=BM_PRESETS, default=DEFAULT_PRESET)
    args = parser.parse_args()
    W, b = load_model(args.model)
    X, y = load_dataset(W, b)
    w, bias, cost, image, p = get_arguments(W, b, X, y, args.id, args.certify)
    p["Preset"] = args.preset
    if full:
        bounds = get_bound_l2 if norm == "l2" else get_bound_linf
        p["UB"], p["LB"] = bounds(w, bias, image, args.radius, workers=args.workers, preset=args.preset)
    _, lower, fopt, _ = solver(w, bias, cost, image, args.radius, p)
    print(fopt, "lower bound", lower)
