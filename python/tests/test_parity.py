"""Create/load a shared MAT fixture, run all six solvers, and compare results.

Run with --help for the command line. Use Octave's -mat7-binary format.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat, savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bmr

SOLVERS = ("bm_l2", "bm_full_l2", "bm_linf", "bm_full_linf", "lp_full_l2", "lp_full_linf")


def cell(values):
    result = np.empty((1, len(values)), dtype=object)
    for i, value in enumerate(values):
        result[0, i] = value
    return result


def create_fixture(path):
    W = [np.array([[.5, -.3], [-.3, .2], [0, .1]]),
         np.array([[.4, .1, -.6], [-.2, .3, .1]])]
    b = [np.array([.05, .06, -.3]), np.array([-.12, .02])]
    image = np.array([.3, .6])
    layers = [image]
    for w, bias in zip(W, b):
        layers.append(np.maximum(w @ layers[-1]+bias, 0))
    u = np.concatenate(layers)
    v = 1e-4*np.random.default_rng(11).normal(size=(len(u), 2))
    savemat(path, dict(Weight=cell(W), Bias=cell([v[:, None] for v in b]),
                       Cost=[1., -1.], Image=image, Radius=.25, Offset=.12,
                       LB=[0., 0., -.3, -.2, -.3, -.2, -.2],
                       UB=[1., 1., .35, .35, -.2, .2, .2],
                       InitU0=u, InitV0=v, StartSearchRank=3., MaxSearchRank=4.),
            oned_as="column")


def run_fixture(path):
    data = loadmat(path)
    W = list(data["Weight"].ravel(order="F"))
    b = [v.ravel() for v in data["Bias"].ravel(order="F")]
    params = {key: data[key] for key in ("LB", "UB", "InitU0", "InitV0")}
    params.update(Display=False, StartSearchRank=params["InitV0"].shape[1]+1)
    for key, typ in (("Offset", float), ("MaxIterations", int), ("MaxSearchRank", int),
                     ("StartSearchRank", int), ("Seed", int), ("WarmStartDuals", bool)):
        if key in data:
            params[key] = typ(data[key].item())
    out = {}
    for name in SOLVERS:
        result = getattr(bmr, name)(W, b, data["Cost"], data["Image"],
                                    float(data["Radius"].item()), params)
        if name.startswith("bm"):
            U, lower, summary, history = result
            fields = dict(U=U, lb=lower, ranks=[step["r"] for step in history], **summary)
            fields["history"] = cell([step["bm"] for step in history])
        else:
            x, f, history = result
            fields = dict(x=x, lp=f, history=history["lp"], iters=history["iter"], status=history["status"])
        out.update({f"{name}_{key}": val for key, val in fields.items()})
    return out


def compare(result, reference, atol=1e-5, rtol=1e-5):
    """Compare primal and certificate outputs modulo factor rotations."""
    def read(data, key):
        return np.asarray(data[key]).squeeze()

    for name in SOLVERS:
        for data in (result, reference):
            status = read(data, name+"_status").item()
            if status not in (0, 1):
                raise AssertionError(f"{name} returned IPOPT status {status}")
        fields = ("lb", "bm", "pgd", "epsilon_gap", "epsilon_feas") if name.startswith("bm") else ("x", "lp")
        for field in fields:
            key = name+"_"+field
            np.testing.assert_allclose(read(result, key), read(reference, key),
                                       atol=atol, rtol=rtol, equal_nan=False, err_msg=key)
        if name.startswith("bm"):
            # U's first row fixes the first column, other columns can rotate.
            key = name+"_U"
            a, b = result[key], reference[key]
            for start in range(0, len(a), 64):
                rows = slice(start, start+64)
                np.testing.assert_allclose(a[rows] @ a.T, b[rows] @ b.T,
                                           atol=atol, rtol=rtol, equal_nan=False, err_msg=key)


def test_fixture_format(tmp_path):
    path = tmp_path / "case.mat"
    create_fixture(path)
    data = loadmat(path)
    nx = data["Image"].size+sum(v.size for v in data["Bias"].ravel())
    assert data["InitU0"].shape == (nx, 1)
    assert data["InitV0"].shape == (nx, int(data["StartSearchRank"].item())-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--create", action="store_true", help="write a toy fixture and exit")
    parser.add_argument("--output", type=Path, default=Path("python_results.mat"))
    parser.add_argument("--compare", type=Path, help="reference results MAT file")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()
    if args.create:
        create_fixture(args.fixture)
    else:
        results = run_fixture(args.fixture)
        savemat(args.output, results, oned_as="column")
        if args.compare:
            compare(results, loadmat(args.compare), args.atol, args.rtol)
            print("All six solver outputs agree within tolerance.")
