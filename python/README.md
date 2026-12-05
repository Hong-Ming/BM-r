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

## Paper tables and timing

From the repository root, the following commands produce an attack upper bound, run the BM verification protocol, and compute tightness curves.

```sh
python python/bench_paper.py --mode pgd --out pgd.json
python python/bench_paper.py --mode bm --models ADV --norm l2 --radii 1.0 --max-images 10 --out adv.json
python python/bench_paper.py --mode tightness --models NOR --norm l2 --radii .1 .3 .5 .7 --out tightness.json
python python/bench_ipopt_timing.py --presets default monotone_mu1e3 warm_tight --include-linf
```

The table grids cover both norms and all three models. Each setting starts at the first correctly classified test image of that model. The default sample size is 1000 for the tables and 10 for tightness. Target offset `certify=j` means digit `(label+j) % 10`. The PGD upper bound counts images on which none of the nine attacks achieved a strictly negative margin. [Experimental protocol, Sections 5 and C](https://arxiv.org/pdf/2211.17244)

The PGD-only sweep defaults to `--pgd-protocol fast`, a single randomly initialized attack per target with 40 projected steps of length radius/8. It uses a unit L2 gradient or the sign of the gradient for L-infinity. BM, BM-Full and tightness default to `--pgd-protocol repository`, the repository Nesterov attack with its per-target stagnation test and 10,000-update limit. **Set the same protocol and seed in both runs when comparing PGD and verifier counts.** Attack budgets and random starts can affect the UB. The JSON records the protocol and seed. The seed for each target is the base seed plus nine times the zero-based image ID plus its target offset.

Verification reuses each PGD point for the first BM factor column. A negative PGD margin skips all BM work on that image. BM-Full computes neuron bounds once per surviving image. A successful IPOPT status (0 or 1) and a finite positive certificate are required for each of the nine classes to label an image robust. Use `--no-early-stop` to finish the remaining targets after an inconclusive certificate. Tightness evaluates both verifiers on every target, including attacked images. A failed class leaves the corresponding setting-wide mean lower bound null.

The runner atomically checkpoints the first completed image and subsequent five-minute intervals in BM runs. A partial setting has `complete: false`. Each JSON setting contains the three image counts, PGD UB, mean image wall time, elapsed setting wall time and per-image class records. Each completed BM class reports IPOPT status, the primal objective, the certificate lower bound, gap and feasibility corrections, and aligned rank and iteration lists. Image wall time includes the attack screen, any bound propagation and the attempted class solves. `--workers` distributes images for PGD and BM, or neurons for full-bound runs. For single-core measurements use one worker and set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1. Both scripts use 1 for unset variables.

For Octave or MATLAB, run `r = bench_paper('l2','bm','ADV-MNIST',1.0,10)` from the repository root. An optional sixth options struct accepts `Seed`, `PgdProtocol`, `IpoptOptions`, `WarmStartDuals` and `NoEarlyStop`. The result struct includes comparable counts, margins and per-image times. Random streams are native to each language.

The timing script prepares one PGD point and one initial factor matrix per pilot case, then reuses them for every preset. Its wall time covers model construction, IPOPT iterations and certificate calculations across all ranks. Data loading and PGD initialization occur before the timer starts. For `warm_tight`, `LiftIpoptOptions` overrides the initial-rank options only after the first rank. The pilot table labels both the absolute target digit and the offset.
