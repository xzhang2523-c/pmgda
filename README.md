# <img src="assets/pmgda.svg" width="60" height="60" align="absmiddle" alt=""> PMGDA

**[PMGDA: A Preference-Based Multiple Gradient Descent Algorithm](https://ieeexplore.ieee.org/document/10960608/)**

Xiaoyuan Zhang, Xi Lin, and Qingfu Zhang

*IEEE Transactions on Emerging Topics in Computational Intelligence* (TETCI), vol. 10, no. 2, pp. 1098–1110, April 2026.

[DOI 10.1109/TETCI.2025.3526459](https://doi.org/10.1109/TETCI.2025.3526459) · [arXiv preprint](https://arxiv.org/abs/2402.09492) · [Cite PMGDA and LibMOON](#citation)

PMGDA searches for a Pareto solution along a chosen preference direction. This standalone PyTorch implementation includes the [gradient solver](pmgda/solver.py) and [PPO training](pmgda/morl/). Both run without installing LibMOON.

[CPU example](#run-the-cpu-example) · [Train and replay a policy](results/morl/#train-and-replay) · [Multi-task learning](results/mtl/) · [VLMOP2](results/vlmop2/)

## MO-Ant results

| Method | Hypervolume ↑ | Angular error ↓ |
|:--|--:|--:|
| LS | 4,962,712 | 2.39° |
| mTche | 4,334,692 | 0.84° |
| **PMGDA** | **4,832,577** | **1.64°** |

The [LibMOON benchmark](results/morl/#mo-ant) measures six preference directions and reports averages over six training seeds. We selected **σ = 0.1** for PMGDA.

Compared with LS, PMGDA reduces angular error from 2.39° to 1.64° while retaining 97.38% of its hypervolume. Compared with mTche, PMGDA achieves 11.49% higher hypervolume with a larger angular error.

![MO-Ant and MO-HalfCheetah returns for LS, mTche and PMGDA](results/morl/figures/returns.png)

## MO-HalfCheetah results

| Method | Hypervolume ↑ | Angular error ↓ |
|:--|--:|--:|
| LS | 5,662,667 | 11.08° |
| mTche | 5,659,655 | 0.12° |
| **PMGDA** | **5,734,623** | **1.33°** |

Run `python scripts/verify_morl.py` to recompute both tables from the archived records using Python's standard library. See [standard deviations and per-ray returns](results/morl/), [PMGDA policy gradients](pmgda/morl/direction.py) and [all results](results/).

## Run the CPU example

The [PMGDA core](pmgda/core.py) uses multiple-gradient descent near the preference ray and a linear program to correct the direction farther away. The core and [Adam solver](pmgda/solver.py) require PyTorch, NumPy and CVXOPT.

In a fresh Python 3.12 environment, run

```sh
git clone https://github.com/xzhang2523-c/pmgda.git
cd pmgda
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

To import `pmgda` in another project, run `python -m pip install .` from this directory.

[The example](example.py) starts three VLMOP1 runs at the same point. Each preference gives the desired ratio of the two **objective values**. After 200 steps, the script checks both objectives against the theoretical intersection of each ray with the Pareto front, allowing an absolute error of 0.035.

| Preference | Target $f_1$ | Target $f_2$ |
|:----------:|-------------:|-------------:|
| 1:4 | 1/9 | 4/9 |
| 1:1 | 1/4 | 1/4 |
| 4:1 | 4/9 | 1/9 |

## Use the core in a training loop

`PMGDACore.get_alpha` takes a Jacobian with one gradient per row, a vector of current losses and a preference index. The returned weights are detached. The example below computes the gradient for one optimizer step.

```python
import torch
from pmgda import PMGDACore

x = torch.tensor([0.2, 0.5], requires_grad=True)
losses = torch.stack(((x - 1).square().sum(), (x + 1).square().sum()))
J = torch.stack([torch.autograd.grad(f, x, retain_graph=True)[0] for f in losses])
core = PMGDACore(n_var=x.numel(), prefs=[[1, 4]])
alpha = core.get_alpha(J, losses, idx=0)
(alpha @ losses).backward()
print(x.grad)
```

For a full optimization run, see [`PMGDASolver` in example.py](example.py). Supply a problem with `n_var` and a differentiable `evaluate(x)`. For $K$ independent points, $n$ variables and $m$ objectives, `x` has shape `(K, n)` and both `prefs` and `evaluate(x)` have shape `(K, m)`. Preference rows must be nonnegative and nonzero. Optional `lbound` and `ubound` constrain the iterates.

`solve(x_init)` returns NumPy arrays for the final points (`x`), their objective values (`y`) and the post-update trajectory (`y_history`). Each iteration computes fresh gradients and evaluates the updated points, so `y` matches both `evaluate(x)` and the last history entry.

## Relation to LibMOON

The [reinforcement learning](pmgda/morl/) and [batched two-objective](pmgda/batched.py) implementations come from [xzhang2523-c/libmoon at 1d17f64](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa). The MORL code maximizes returns and uses a relative tolerance. The loss solver below minimizes objectives and uses an absolute tolerance. See [experiment sources and settings](results/).

Adapted from [LibMOON at b43d825](https://github.com/xzhang2523/libmoon/tree/b43d8252ec0deba940786dc7fdbb05d1728b467c). The upstream [PMGDA weights](https://github.com/xzhang2523/libmoon/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/solver/gradient/methods/pmgda_solver.py) and [MGDA prediction](https://github.com/xzhang2523/libmoon/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/solver/gradient/methods/core/mgda_core.py) are collected in `pmgda/core.py`. The [upstream settings](https://github.com/xzhang2523/libmoon/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/config/pmgda.json) are now constructor defaults. The distance tolerance is 0.01 (`h_eps` in the core, `h_tol` in the solver) and `sigma` is 0.95.

The local Adam solver omits LibMOON's plotting and hypervolume tracking. The [tests](tests/) cover both PMGDA branches, the archived data, and optional MuJoCo training and replay. See the [LibMOON](LICENSE.libmoon) and [PG-MORL](LICENSE.pgmorl) licenses.

## Citation

If you use PMGDA in your research, please cite the [IEEE TETCI article](https://doi.org/10.1109/TETCI.2025.3526459). If you use the implementation or benchmarks here, please also cite [LibMOON (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/03ce71224741e6596059b8680a62978b-Abstract-Datasets_and_Benchmarks_Track.html).

### PMGDA

```bibtex
@article{zhang2026pmgda,
  title   = {{PMGDA}: A Preference-Based Multiple Gradient Descent Algorithm},
  author  = {Zhang, Xiaoyuan and Lin, Xi and Zhang, Qingfu},
  journal = {IEEE Transactions on Emerging Topics in Computational Intelligence},
  year    = {2026},
  month   = apr,
  volume  = {10},
  number  = {2},
  pages   = {1098--1110},
  doi     = {10.1109/TETCI.2025.3526459},
  url     = {https://doi.org/10.1109/TETCI.2025.3526459}
}
```

### LibMOON

```bibtex
@inproceedings{NEURIPS2024_03ce7122,
  title     = {{LibMOON}: A Gradient-based {MultiObjective} {OptimizatioN} Library in {PyTorch}},
  author    = {Zhang, Xiaoyuan and Zhao, Liang and Yu, Yingying and Lin, Xi and Chen, Yifan and Zhao, Han and Zhang, Qingfu},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  pages     = {2026--2044},
  year      = {2024},
  doi       = {10.52202/079017-0065},
  url       = {https://doi.org/10.52202/079017-0065}
}
```
