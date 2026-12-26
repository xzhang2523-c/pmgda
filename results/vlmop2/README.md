# VLMOP2

[All benchmarks](../) · [Upstream experiments](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa#pareto-solutions-on-vlmop2) · [PSL reproduction guide](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/academic/vlmop2-psl.md)

Both studies minimize two objectives and measure hypervolume with reference (1, 1). Tables show means and population standard deviations over seeds 0–4. Each plot shows seed 0. The source provides the four figures below for these comparisons.

| PMGDA setting | Points per seed | Mean HV ↑ | Mean preference angle ↓ |
|:--|--:|--:|--:|
| Finite solutions | 8 | 0.281 | 0.417° |
| Pareto set learning | 20 | 0.319 | 0.343° |

## Finite solutions

Each solver optimized ten decision variables for 500 steps of size 0.01. The red curve is the true front. The black points are the returned solutions.

![Finite solutions and target rays](pareto-solutions.png)
![Five-seed finite solver metrics](solver-metrics.png)

## Pareto set learning

Each network trained for 3,000 Adam steps with a batch size of 128 and a learning rate of 0.001. Each line links a requested preference with the corresponding output. The [batched two-objective solver](../../pmgda/batched.py) computes the PMGDA coefficients for independent samples.

![VLMOP2 preference-to-objective mappings](psl-solutions.png)
![Five-seed Pareto set learning metrics](psl-metrics.png)
