# QE-MC-fPINN Code

This repository contains the Python implementation used for the paper:

**Qingkui Ma, Hehu Xie, Xiaobo Yin.**  
**Quadrature-Enhanced Monte Carlo fPINN Method for High-Dimensional Fractional PDEs**  
arXiv:2604.19601, submitted on April 21, 2026.  
Paper: [https://arxiv.org/abs/2604.19601](https://arxiv.org/abs/2604.19601)  
PDF: [https://arxiv.org/pdf/2604.19601](https://arxiv.org/pdf/2604.19601)

## Overview

The code implements a quadrature-enhanced Monte Carlo fractional physics-informed neural network (QE-MC-fPINN) framework for bounded-domain fractional PDEs involving the fractional Laplacian. The main ingredients are:

- a geometry-adaptive near-field / far-field decomposition of the fractional Laplacian,
- Gauss-Jacobi quadrature for singular radial integrals,
- Gauss quadrature for regular radial integrals,
- Monte Carlo sampling for angular variables,
- boundary-aware trial functions for low-regularity solutions.

This folder currently contains two standalone scripts:

- `fPE.py`: stationary fractional Poisson equation experiments,
- `fADE.py`: time-dependent fractional advection-diffusion equation experiments.

## File Description

### `fPE.py`

`fPE.py` solves bounded-domain fractional Poisson equations on the unit ball using the QE-MC-fPINN discretization of the fractional Laplacian.

Main features:

- supports spatial dimensions `d = 1, 2, 3` and, in principle, higher dimensions,
- supports multiple benchmark exact solutions through `--problem`,
- uses Gauss-Jacobi quadrature for the singular near-field radial integral,
- uses Gauss quadrature for the regular interior far-field radial integral,
- uses Monte Carlo angular sampling on the hemisphere,
- includes chunked evaluation to reduce memory pressure in higher dimensions.

Key command-line arguments:

- `--dim`: spatial dimension,
- `--alpha`: order of the fractional Laplacian,
- `--problem`: benchmark problem index (`1` to `7`),
- `--epochs`: number of training epochs,
- `--n_f`: number of collocation points,
- `--n_mc_near`, `--n_mc_far1`, `--n_mc_far2`: Monte Carlo sample sizes for the three spatial components,
- `--n_jacobi`: number of Gauss-Jacobi points,
- `--n_gauss`: number of Gauss points,
- `--device`: compute device,
- `--save_dir`: output directory for checkpoints and training history.

Outputs:

- trained model checkpoint in `.pth` format,
- training history in `.json` format, including loss, relative `L^2` error, and timing information.

### `fADE.py`

`fADE.py` solves time-dependent fractional advection-diffusion equations with a Caputo time derivative and a fractional Laplacian spatial operator.

Main features:

- supports bounded-domain time-dependent experiments on the unit ball,
- includes both smooth and singular benchmark solutions through `--problem`,
- uses the same QE-MC-fPINN spatial discretization strategy as `fPE.py`,
- computes the Caputo derivative using Gauss-Jacobi quadrature in time,
- optionally includes the drift term `v \cdot \nabla u`,
- uses EMA evaluation and optional fixed collocation / fixed directions for more stable training.

Key command-line arguments:

- `--dim`: spatial dimension,
- `--alpha`: order of the fractional Laplacian,
- `--gamma`: order of the Caputo derivative,
- `--T`: final time,
- `--problem`: benchmark problem index (`0` for smooth, `1` for singular),
- `--use_drift`: whether to include the advection term,
- `--n_tau`: number of Gauss-Jacobi points for the time-fractional quadrature,
- `--n_mc_near`, `--n_mc_far1`, `--n_mc_far2`: Monte Carlo sample sizes for the spatial operator,
- `--device`: compute device,
- `--save_dir`: output directory.

Outputs:

- trained model checkpoint in `.pth` format,
- training history in `.json` format, including residual loss, relative `L^2` error, and timing information.

## Requirements

The scripts depend on the following Python packages:

- `numpy`
- `scipy`
- `torch`

No external dataset is required. All benchmark data are generated analytically inside the scripts.

## Quick Start

Run the stationary fractional Poisson solver:

```bash
python fPE.py --dim 2 --alpha 1.5 --problem 1 --device cuda:0
```

Run the time-dependent fractional advection-diffusion solver:

```bash
python fADE.py --dim 2 --alpha 1.5 --gamma 0.5 --problem 1 --device cuda:0
```

If CUDA is not available, replace `--device cuda:0` with `--device cpu`.

## Notes on Device Settings

The current script defaults were written for the authors' local environment and include explicit CUDA device strings such as `cuda:4` or `cuda:2`. When running the code on another machine, it is recommended to set `--device` manually.

Examples:

```bash
python fPE.py --device cuda:8
python fADE.py --device cuda:0
```

## Reproducibility Note

This folder provides the core scripts used for the QE-MC-fPINN experiments reported in the paper above, in particular for the fractional Poisson equation and the time-dependent fractional advection-diffusion equation benchmarks implemented here.

For transparency, we also note that **other comparison data reported in the paper were obtained by running the public code**

[https://github.com/zheyuanhu01/Tempered_Fractional_PINN](https://github.com/zheyuanhu01/Tempered_Fractional_PINN)

under the corresponding experimental settings.

## Citation

If you use this code, please cite:

```bibtex
@article{ma2026qemcfpinn,
  title   = {Quadrature-Enhanced Monte Carlo fPINN Method for High-Dimensional Fractional PDEs},
  author  = {Ma, Qingkui and Xie, Hehu and Yin, Xiaobo},
  journal = {arXiv preprint arXiv:2604.19601},
  year    = {2026}
}
```

## Contact

For questions regarding the code or the paper, please contact the authors through the paper information on arXiv.
