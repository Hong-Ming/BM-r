# Tight Certification of Adversarially Trained Neural Networks via Nonconvex Low-Rank Semidefinite Relaxations
#### Authors: [Hong-Ming Chiu](https://hong-ming.github.io/), [Richard Y. Zhang](https://ryz.ece.illinois.edu)
#### [Link to Paper](https://arxiv.org/abs/2211.17244)
#### Citation:
```
@article{chiu2023tight,
  title={Tight Certification of Adversarially Trained Neural Networks via Nonconvex Low-Rank Semidefinite Relaxations},
  author={Chiu, Hong-Ming and Zhang, Richard Y},
  year={2023}
}
```
## Implementations

The repository contains MATLAB, GNU Octave and Python implementations of the paper's low-rank SDP verification method. Each includes L2 and L-infinity BM relaxations, their full variants with neuron bounds, the LP relaxations used to compute those bounds, and projected gradient attacks.

### MATLAB and GNU Octave

Put the IPOPT MATLAB interface or the `ipopt-octave` MEX bridge on the search path. The interface must provide `[x, info] = ipopt(x0, funcs, options)` and an IPOPT build with MUMPS. From the repository root, run one of the four example scripts.

```matlab
run_bm_l2
% Other examples: run_bm_full_l2, run_bm_linf, run_bm_full_linf
```

The examples load the bundled ADV-MNIST model and select the first correctly classified image. The full variants compute preactivation bounds layer by layer. MATLAB can distribute this work with Parallel Computing Toolbox. GNU Octave executes the same `parfor` loops serially.

### Python

The Python package uses cyipopt and the same MAT files. From the repository root, run

```sh
cd python
python run_bm_l2.py --model ADV-MNIST --id 0
```

Both interfaces default to MUMPS, adaptive barrier updates, tolerance 1e-6 and acceptable tolerance 1e-3. BM allows 1000 iterations per rank and the LP routines allow 10000. Set `MaxIterations` for a different cap or `IpoptOptions` for individual IPOPT overrides. Use shared initial factors to compare languages. Dual warm starts at rank lifts are opt-in. [Python setup, parameter conventions and parity tests](python/README.md)

## Author
Name  : Hong-Ming Chiu

Email : hmchiu2 [at] illinois.edu

Website : [https://hong-ming.github.io](https://hong-ming.github.io/)

## License
MIT License

