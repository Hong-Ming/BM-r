# BM-r for Python

Install from the repository root with `python -m pip install -e ./python`. Use a double-precision IPOPT installation with MUMPS and cyipopt. The editable checkout locates the bundled MAT files in `MNIST/`. For a wheel installation, pass their directory as `data_dir` to the data loaders. [Paper protocols, figure commands and results](../README.md#reproducing-the-paper)

## Solve one target

From the repository root, run

```sh
python python/run_bm_l2.py --model ADV-MNIST --radius 1 --id 0 --certify 1
python python/run_bm_full_linf.py --model ADV-MNIST --radius 0.1 --id 0 --workers 9
```

Image indices start at zero within the correctly classified test set. The target offset runs from 1 to 9. For true label $y$ and offset $j$, the target digit is $(y+j)\bmod 10$. BM-Full computes neuron bounds before starting the staircase. When calling parallel routines from a script, guard the entry point with `if __name__ == "__main__":`.

The four BM functions return `(U, lb, fopt, history)`. The history contains each rank, its iteration count, and the objective trace starting at iteration zero. `fopt` includes the PGD and BM objectives, final IPOPT status, gap and feasibility corrections. The two LP functions return the primal vector, objective, and history.

## Solver parameters

Pass a dictionary as the sixth argument. The primary `Preset` defaults to `monotone_warm_lift` and `FallbackPreset` to `adaptive_loqo`. A rank-capped primary with $\epsilon_{\mathrm{feas}}>10^{-6}$ triggers one retry from the original factors. The larger lower bound wins. Equal bounds favor the smaller final rank, then the primary. `fopt["attempts"]` records each lower bound, status, feasibility correction, ranks and iteration counts. The returned factor and history belong to `selected_attempt`.

Use `Preset="default"` to select the original adaptive, cold-dual policy and `FallbackPreset=None` to disable retries. The Python paper runner accepts the equivalent `--preset default --fallback-preset none`. In MATLAB/Octave, set `Params.Preset = 'default'` and `Params.FallbackPreset = ''`. Run `python python/bench_paper.py --help` for the full preset list.

Both language interfaces accept `Offset`, `UB`, `LB`, `StartSearchRank`, `MaxSearchRank`, `MaxIterations`, `Seed`, `InitU0`, `InitV0`, `Display`, and `Debug`. `IpoptOptions` overrides individual primary IPOPT settings. `LiftIpoptOptions` applies overrides at lifted ranks, and `WarmStartDuals` controls dual transfer. The fallback uses its own preset. Python also accepts snake_case names. For cross-language tests, share the neuron bounds and both initial factors. The two languages use different random streams.

## Benchmark output

`bench_paper.py` records per-image PGD and total wall time and per-target solve time, PGD margin, BM objective, lower bound, status, corrections and iteration counts. Class time includes any retry. `total_iters` refers to the selected history. Sum the iteration lists in `attempts` for total work. Tightness mode evaluates both verifiers on all targets. The JSON gives successful class counts and a full-set mean when all classes succeeded. `plot_tightness.py` reproduces the replication's successful-target averages from the per-class records.

For a PGD-only upper bound comparable to the verifier screen, use `--mode pgd --pgd-protocol repository` with the same seed. PGD-only mode also offers a faster 40-step attack, its default. For a single-target solver timing diagnostic, run the following from the repository root. This diagnostic reuses identical initial factors for each preset, disables retries, and excludes PGD from its timer. Per-rank IPOPT logs and iteration diagnostics require IPOPT 3.14 or later. The diagnostic preset `absolute_tol_1e-3` sets the overall, dual, constraint and complementarity tolerances to $10^{-3}$.

```sh
python python/bench_ipopt_timing.py --cases NOR_l2 --presets default monotone_warm_lift adaptive_loqo --outdir diagnostics
```

## Tests and cross-language comparison

From the `python/` directory, run

```sh
python tests/test_derivatives.py
python -m pytest tests
```

The derivative and protocol tests run without cyipopt. They check the sparse constraint derivatives, lower-triangular Hessians, certificate matrix products, and staircase bookkeeping. With both IPOPT interfaces installed, run

```sh
python tests/test_parity.py case.mat --create
octave-cli -q --eval "pkg load ipopt; addpath('tests'); octave_reference('case.mat','octave_results.mat');"
python tests/test_parity.py case.mat --output python_results.mat --compare octave_results.mat
```

The fixture shares the model, neuron bounds and factors. The comparison covers all six solvers. It checks termination, objectives, corrections, lower bounds, LP primals and BM Gram matrices. The Gram matrices allow sign changes and rotations of the factors. The absolute and relative comparison tolerances both default to $10^{-5}$.
