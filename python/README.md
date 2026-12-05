# BM-r for Python

The four BM solvers return the lifted factor, the certificate lower bound, an objective summary, and one objective trace per search rank. The two LP relaxations return the primal vector, objective and history. Each history includes iteration zero. The BM summary includes the final IPOPT status, iteration count, PGD objective, BM objective, duality gap and feasibility correction.

## Run an experiment

From this directory, on a machine with IPOPT and MUMPS available, run

```sh
python -m pip install -e .
python run_bm_l2.py --model ADV-MNIST --radius 1 --id 0 --certify 1
python run_bm_full_linf.py --radius 0.1 --workers 10
```

The other entry points are `run_bm_full_l2.py` and `run_bm_linf.py`. All four use the correctly classified test subset. The public data loaders locate the repository's sibling `MNIST/` directory in an editable checkout. For a wheel installation, pass the path to those MAT files as `data_dir` to the loaders. Python image indices start at zero. `get_arguments(..., one_based=True)` accepts MATLAB indices. Full variants calculate hidden preactivation bounds before starting the staircase. Use `workers=1` for serial bound computation. Guard parallel calls in scripts with `if __name__ == "__main__":`.

## Reproduce a solve

Pass a parameters dictionary as the sixth solver argument. Both implementations accept `Offset`, `UB`, `LB`, `Display`, `Debug`, `StartSearchRank`, `MaxSearchRank`, `Seed`, `InitU0`, `InitV0`, `MaxIterations`, `IpoptOptions` and `WarmStartDuals`. Python also accepts snake_case keys. Use finite preactivation bounds from the matching bound routine for the full formulations.

A seed reproduces PGD and random factor initialization within one implementation. For a cross-language comparison, share `InitU0` (the entire first factor column, input followed by hidden activations), `InitV0` of shape `(nx, StartSearchRank-1)`, and the same bounds. With a supplied first column, the reported `pgd` value is its objective. Each rank lift reuses the primal point. Setting `WarmStartDuals=True` also transfers the constraint multipliers and extends both variable-bound multiplier vectors with zeros.

## Verification

```sh
python tests/test_derivatives.py
python -m pytest tests
```

The derivative checks use NumPy and SciPy and run without an IPOPT installation. They exercise objective and constraint derivatives, the lower-triangular Hessian, its matrix-vector product and the symmetric certificate matrix.

On a machine with both solver interfaces configured, run

```sh
python tests/test_parity.py case.mat --create
octave -q --eval "addpath('tests'); octave_reference('case.mat','octave_results.mat')"
python tests/test_parity.py case.mat --output python_results.mat --compare octave_results.mat
```

The fixture uses MATLAB cells `Weight` and `Bias`, numeric `Cost`, `Image`, `Radius`, `LB`, `UB`, `InitU0` and `InitV0`. Optional scalar fields include `Offset`, rank and iteration limits, `Seed` and `WarmStartDuals`. Both result files contain solver-prefixed fields, including histories and status. The comparison checks successful termination, objectives, certificate corrections, bounds, LP primals and BM Gram matrices. Gram matrices allow for sign changes and rotations of the factors. The default absolute and relative tolerances are both 1e-5. Distinct optimizers of a degenerate problem can agree in objective and differ in the primal comparison.
