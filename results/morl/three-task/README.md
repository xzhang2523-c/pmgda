# Earlier three-task comparison

[Current six-seed benchmark](../) · [Original three-task report](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/results/morl/three-task)

This experiment used **three seeds and a decaying learning rate**. PMGDA used σ = 0.6 across all tasks. Keep these measurements separate from the fixed-step six-seed comparison.

![Three-task comparison of LS, mTche and PMGDA](ls-mtche-pmgda.png)

| Task | PMGDA mean absolute angle error | Recorded preference decisions |
|:--|--:|:--|
| [MO-Ant](mo-ant.png) | 0.45° | [PMGDA](decisions/ant-pmgda.json) · [mTche](decisions/ant-mtche.json) |
| [MO-HalfCheetah](mo-halfcheetah.png) | 0.34° | [PMGDA](decisions/halfcheetah-pmgda.json) · [mTche](decisions/halfcheetah-mtche.json) |
| [MO-Swimmer](mo-swimmer.png) | 0.73° | [PMGDA](decisions/swimmer-pmgda.json) · [mTche](decisions/swimmer-mtche.json) |

For each task and method, six rays and seeds 0–2 yield 18 policies. Average the ten evaluation returns per policy before computing its angular deviation. The table reports the mean over those 18 deviations. Both return coordinates are maximized.

The [validation runs](validation.json) used seeds 3 and 4. The [initial stage](initial.json) trained for 512 updates. The [second stage](returns.json) resumed each model for 128 more updates with the observation statistics frozen and Adam reset. The two stages started at learning rates of 0.0003 and 0.00005 respectively. The [original scripts](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/scripts/morl_results) implement that schedule.
