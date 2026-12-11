# Tight Certification of Adversarially Trained Neural Networks via Nonconvex Low-Rank Semidefinite Relaxations

BM-r computes lower bounds on the margin between a ReLU classifier's predicted class and a target class under an $\ell_2$ or $\ell_\infty$ input perturbation. A positive lower bound for every competing class certifies the image. BM uses a low-rank semidefinite relaxation. BM-Full adds bounds on the hidden neurons. Projected gradient descent (PGD) supplies an upper bound and the initial point for both methods.

## Authors

[Hong-Ming Chiu](https://hong-ming.github.io/) and [Richard Y. Zhang](https://ryz.ece.illinois.edu). Contact Hong-Ming at hmchiu2 [at] illinois.edu. [Paper](https://arxiv.org/abs/2211.17244)

## Requirements and quick start

All three interfaces use double-precision IPOPT with the MUMPS linear solver. The MNIST test data and ADV, LPD and NOR model weights are bundled. Run the following examples from the repository root.

**MATLAB.** Put a mexIPOPT-compatible `ipopt` MEX on the MATLAB path. Its interface is `[x, info] = ipopt(x0, funcs, options)`. In MATLAB, run

```matlab
which ipopt
run_bm_l2
```

**GNU Octave.** Install IPOPT from your package manager (`sudo apt install octave coinor-libipopt-dev`, `brew install octave ipopt`, conda-forge `ipopt`, or the official Windows ZIP), then install the prebuilt [ipopt-octave](https://github.com/ryz-codes/ipopt-octave) package for your platform from its [releases](https://github.com/ryz-codes/ipopt-octave/releases). No compiler is needed.

```octave
pkg install ipopt-0.2.0-linux-x86_64.tar.gz   % or the macos-arm64 / windows-x86_64 archive
pkg load ipopt
run_bm_l2
```

**Python.** Use Python 3.9 or later with cyipopt linked to IPOPT. The editable install adds the Python dependencies and reads the data from this checkout.

```sh
python -m pip install -e ./python
python python/run_bm_l2.py --model ADV-MNIST --radius 1 --id 0 --certify 1
```

Each example solves for one target of the first correctly classified image. The other example names are `run_bm_linf`, `run_bm_full_l2`, and `run_bm_full_linf`. For direct solver calls, the third output contains the objective, IPOPT status and certificate corrections. The second output is the certificate lower bound. [Python API and verification tests](python/README.md)

## Solver settings

The primary preset, `monotone_warm_lift`, uses a monotone barrier with $\mu_0=10^{-3}$. Each higher rank reuses the previous primal and dual solution. This typically reaches a certificate in fewer iterations on the test models. If the staircase reaches its rank cap with $\epsilon_{\mathrm{feas}}>10^{-6}$, `adaptive_loqo` retries from the original factors using an adaptive barrier with the LOQO oracle. Different multipliers can give a tighter certificate at a similar primal objective. BM-r keeps the larger lower bound and records both attempts. IPOPT's tolerance is $10^{-6}$ and its acceptable tolerance is $10^{-3}$, with up to 1,000 iterations per BM rank and 10,000 per neuron-bound solve. Set `Preset` and `FallbackPreset` to choose other policies.

The optional `monotone_gentle_lift` preset grows the Hessian shift more gently (`perturb_inc_fact=1.5`, `perturb_inc_fact_first=2.0`). It starts at $\mu_0=10^{-3}$ and warm-starts lifted ranks at $\mu_0=10^{-5}$. On ADV $\ell_2$, it used 181 iterations for image 0 at radius 1 (target offset 1) and 114, 107 and 145 for image 1 at radius 0.5 (offsets 9, 5 and 6). The default used 238, 212, 194 and 200 iterations on those cases, respectively. On the first 10 ADV images at radius 1, both presets certified all 63 class solves attempted after PGD screening. Total iterations including retries fell from 21,069 to 13,623 (35%). A wall-time gain has yet to be established.

## Reproducing the paper

### Tightness curves

These commands evaluate the grid used in the replication. Each point uses the first 10 correctly classified images and all nine target classes, including targets on attacked images. The plot averages PGD margins and the returned certificate lower bounds. For each verifier it excludes unsuccessful solves and reports the number of bounds used.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python python/bench_paper.py --mode tightness --models ADV LPD --norm l2 \
  --radii 0.5 1 1.5 2 2.5 --max-images 10 --seed 0 --class-workers 9 --workers 9 --out results/l2-adv-lpd.json
python python/bench_paper.py --mode tightness --models NOR --norm l2 \
  --radii 0.2 0.4 0.6 0.8 1 1.2 --max-images 10 --seed 0 --class-workers 9 --workers 9 --out results/l2-nor.json
python python/bench_paper.py --mode tightness --models ADV --norm linf \
  --radii 0.1 0.2 --max-images 10 --seed 0 --class-workers 9 --workers 9 --out results/linf-adv.json
python python/plot_tightness.py results/l2-adv-lpd.json results/l2-nor.json results/linf-adv.json --out-dir figures
```

### Tables 1 and 3

Start the clock before PGD. A negative PGD margin marks the image as attacked and skips verification. Otherwise, solve all nine classes in parallel, one BLAS thread per class. The per-image wall time includes PGD, any BM-Full bound calculations, and the last class to finish. Average over all images, including those screened out by PGD.

The following commands run the paper's radius grids for all three models, with 1,000 correctly classified images per setting. Use `--max-images 10 --models ADV --norm l2 --radii 1` on each verifier to reproduce the timing subset reported below.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python python/bench_paper.py --mode bm --norm both --max-images 1000 --seed 0 \
  --class-workers 9 --workers 1 --skip-attacked --no-early-stop --out results/tables-bm.json
python python/bench_paper.py --mode bm_full --norm both --max-images 1000 --seed 0 \
  --class-workers 9 --workers 9 --skip-attacked --no-early-stop --out results/tables-bm-full.json
```

For the same timing protocol in MATLAB or Octave, run `r = bench_paper('l2','bm','ADV',1,10)`. Use `'bm_full'` for BM-Full. MATLAB uses a Parallel Computing Toolbox process pool. Octave launches independent `octave-cli` processes on POSIX systems. The Python JSON and MATLAB/Octave result struct report the settings, per-image times, per-target ranks and iterations, and which attempts ran.

### Results

Across 16 $\ell_2$ model-radius settings, the typical verifier mean agreed with the paper's exact data to about $0.001$. The median absolute differences were $0.00033$ for BM and $0.00187$ for BM-Full. The largest BM-Full difference was $0.073$ at ADV radius $2.5$, where one iteration-limited target was excluded from the replication mean. On ADV at radius $1$, IPOPT took 226 s per image for BM and 72 s for BM-Full on a Ryzen server with one core per class. The paper reports 28 s and 47 s, respectively, with Knitro on an M1 Pro. IPOPT regularized the indefinite Hessian on nearly every rank-3 iteration, damping steps where the original solver could take a trust-region step.

## Citation

```bibtex
@article{chiu2023tight,
  title={Tight Certification of Adversarially Trained Neural Networks via Nonconvex Low-Rank Semidefinite Relaxations},
  author={Chiu, Hong-Ming and Zhang, Richard Y},
  year={2023}
}
```

## License

[MIT License](LICENSE.md)
