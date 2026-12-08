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

Pass a parameters dictionary as the sixth solver argument. Both implementations accept `Offset`, `UB`, `LB`, `Display`, `Debug`, `StartSearchRank`, `MaxSearchRank`, `Seed`, `InitU0`, `InitV0`, `MaxIterations`, `IpoptOptions`, `LiftIpoptOptions` and `WarmStartDuals`. Python also accepts snake_case keys. Use finite preactivation bounds from the matching bound routine for the full formulations.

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

Verification uses all nine PGD points to screen each image, then reuses each point as the first factor column for its target. By default, a strictly negative PGD margin skips verification for that image (`--skip-attacked`). BM-Full computes neuron bounds once per surviving image. Both BM modes then solve the nine targets concurrently in separate processes with one BLAS thread each. Image `wall_s` runs from the start of PGD through completion of the class batch, including bounds and process overhead. `pgd_wall_s` records the shared attack time. Each attempted class records its own solve time, IPOPT status, primal objective, certificate lower bound, gap and feasibility corrections, ranks and iterations per rank.

The paper protocol uses `--class-workers 9 --no-early-stop`. For a serial comparison, use `--class-workers 1` with the same inputs and seed. To reproduce serial early stopping, add `--early-stop`. With multiple workers, early stopping finishes the current batch and skips later batches after a failed or nonpositive certificate. `--no-skip-attacked` runs the requested targets even on an attacked image and preserves the attack verdict. A robust verdict requires successful IPOPT status (0 or 1) and finite positive lower bounds on all nine targets. For diagnostics, `--first-image` selects a zero-based start and `--certify 6 7` selects two target offsets for BM. Tightness evaluates all targets with both verifiers, including attacked images. A failed class leaves the corresponding setting-wide mean lower bound null.

The optional presets `monotone_small_mu` and `monotone_warm_lift` both use IPOPT's monotone barrier with $\mu_{\mathrm{init}}=10^{-3}$. The second also carries the previous constraint and bound multipliers into each rank lift, with IPOPT's standard warm-start pushes. All presets use the existing primal rank lift. The runner defaults to the repository's IPOPT settings. For example, from the repository root:

```sh
python python/bench_paper.py --mode bm --models ADV --norm l2 --radii 1 --max-images 1 --preset monotone_warm_lift --out adv.json
octave-cli -q --eval "opts=struct('Preset','monotone_warm_lift'); r=bench_paper('l2','bm','ADV',1,1,opts); save('-v7','adv.mat','r');"
```

For the monotone-first retry protocol, add `--fallback-preset adaptive_loqo` to the Python command or set `opts.FallbackPreset = 'adaptive_loqo'` before calling `bench_paper`. The four BM solvers also accept `FallbackPreset` directly. Omitting it runs one staircase. A retry runs once when the primary reaches `MaxSearchRank` with $\epsilon_{\mathrm{feas}}>10^{-6}$. It starts at the original rank with identical initial factors and neuron bounds. The fallback preset supplies its own IPOPT and dual warm-start settings. The rank limits and `MaxIterations` apply to both attempts.

The solver summary and each attempted class record include `fallback_ran`, `fallback_preset`, `selected_attempt`, and an ordered `attempts` list (primary first). Each attempt records its lower bound, rank path, iterations per rank, final status, and feasibility correction. The factor, certificate and objective history all come from the attempt with the larger finite lower bound. Equal bounds favor the smaller final rank, then the primary. The class’s `total_iters` describes the selected history. Sum the iteration lists across `attempts` for total work. Class wall time includes the retry.

Octave launches independent `octave-cli` processes on POSIX systems. MATLAB uses a local process pool. Make the IPOPT interface available on the parent search path. The sixth argument accepts `ClassWorkers`, `NoEarlyStop`, `SkipAttacked`, `FirstImage`, `Certify`, `Preset`, `FallbackPreset`, `Seed`, `PgdProtocol`, `IpoptOptions`, `LiftIpoptOptions` and `WarmStartDuals`. The returned struct records the options and per-image results. Each language uses its native random stream.

Python records the selected protocol in the JSON configuration and checkpoints the first completed image and subsequent five-minute intervals in BM runs. A partial setting has `complete: false`. Each setting contains the three image counts, PGD UB, mean image wall time, elapsed setting time and per-image class records. `--workers` controls workers for PGD images, BM images when `--class-workers 1`, or neuron bounds for BM-Full. Use a single image worker for per-image parallel timings. For single-threaded serial comparisons, start both runners with `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1`.

The timing script prepares one PGD point and one initial factor matrix per pilot case, then reuses them for every preset. Its wall time covers model construction, IPOPT iterations and certificate calculations across all ranks. Data loading and PGD initialization occur before the timer starts. For `warm_tight`, `LiftIpoptOptions` overrides the initial-rank options only after the first rank. The pilot table labels both the absolute target digit and the offset.
