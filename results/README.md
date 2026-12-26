# PMGDA benchmarks from LibMOON

[MO-Ant](morl/#mo-ant) · [MO-HalfCheetah](morl/#mo-halfcheetah) · [MO-Swimmer](morl/three-task/) · [Multi-task learning](mtl/) · [VLMOP2](vlmop2/)

These files preserve measurements from [xzhang2523-c/libmoon, revision `1d17f64`](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa). Use the [TETCI article](https://doi.org/10.1109/TETCI.2025.3526459) for the original paper's experiments. The results below use LibMOON's own implementations and evaluation protocols.

| Study | Included measurements | Implementation |
|:--|:--|:--|
| [Fixed-step MORL](morl/) | 648 policy records across validation, reference and test runs, including a 216-policy comparison | [Training](../pmgda/morl/train.py), [preference decisions](../pmgda/morl/direction.py), [replay](../pmgda/morl/replay.py), [verification](../scripts/verify_morl.py) |
| [Earlier MORL](morl/three-task/) | Three tasks, three seeds, σ = 0.6, two training stages | [Original two-stage trainer](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/scripts/morl_results) |
| [Multi-task learning](mtl/) | Five datasets, 500 final loss pairs and PMGDA validation trials | [Batched weights](../pmgda/batched.py), [upstream training](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/scripts/mtl_results) |
| [VLMOP2](vlmop2/) | Finite solutions and Pareto set learning, each with five-seed metrics | [Batched weights](../pmgda/batched.py), [upstream PSL scripts](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/scripts/vlmop2_psl) |

## Source files

The underlying PNG, PDF, CSV, JSON and ZIP files are unchanged. The reports here describe how to use them in this repository.

| Local path | Upstream at the pinned revision |
|:--|:--|
| [morl/](morl/) | [results/morl/](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/results/morl) |
| [mtl/losses/](mtl/losses/) | [results/mtl/losses/](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/results/mtl/losses) |
| [vlmop2/](vlmop2/) | [docs/figures/vlmop2/](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/docs/figures/vlmop2) |
| [pmgda/morl/](../pmgda/morl/) | Adapted from the fixed-step [reproduction archive](morl/reproduction.zip), using its two MuJoCo models, PPO primitives and policy-gradient code |
| [pmgda/batched.py](../pmgda/batched.py) | [VLMOP2 directions](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/scripts/vlmop2_psl/directions.py), [MTL directions](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/scripts/mtl_results/loss_directions.py), [ray components](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/libmoon/solver/gradient/methods/pmgda_solver.py) and [boundary checks](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/libmoon/util/ray_boundary.py) |

The [original PG-MORL tasks](https://github.com/mit-gfx/PGMORL/tree/71fd9ac1128ca129de4a7c8725d5f650e329379f) supply the Ant and HalfCheetah environments. See the [PG-MORL license](../LICENSE.pgmorl) and [LibMOON license](../LICENSE.libmoon).
