# Multi-task learning

[All benchmarks](../) · [Upstream protocol](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/results/mtl)

Each figure compares PMGDA with nine baselines. Each method has ten networks trained with seed 0. Each JSON contains the individual test loss pairs, the preference grid and four PMGDA validation trials. Lower losses and higher hypervolume (HV) are better.

| Dataset | Test examples | Tolerance | σ | Validation HV | Test HV | Loss pairs |
|:--|--:|--:|--:|--:|--:|:--|
| [Adult](losses/adult.png) | 9,769 | 0.01 | 0.50 | 0.67182 | 0.66818 | [JSON](losses/adult.json) |
| [Credit](losses/credit.png) | 6,000 | 0.01 | 0.50 | 0.58133 | 0.56074 | [JSON](losses/credit.json) |
| [COMPAS](losses/compas.png) | 1,235 | 0.003 | 0.95 | 0.34993 | 0.35137 | [JSON](losses/compas.json) |
| [MultiMNIST](losses/mnist.png) | 20,000 | 0.01 | 0.50 | 6.07420 | 6.25574 | [JSON](losses/mnist.json) |
| [Multi-Fashion-MNIST](losses/fashion.png) | 20,000 | 0.003 | 0.50 | 4.72798 | 4.74215 | [JSON](losses/fashion.json) |

The table gives PMGDA's selected validation HV and the test HV computed from the ten final test pairs in each file. Tabular objectives are binary cross-entropy and relaxed equality-of-opportunity difference. Their reference point is (1, 1). Image objectives are bottom-right and upper-left classification losses with reference (3, 3). Compare methods within a dataset. Only PMGDA received the additional parameter search.

![PMGDA and nine baselines on Adult](losses/adult.png)

## Combining shared and private gradients

[The batched PMGDA implementation](../../pmgda/batched.py) uses the shared gradients to choose coefficients, then applies those coefficients to all parameters. For a batch of independent models, `jacobian` has shape `(batch, 2, parameters)`, with shared parameters first. Both `losses` and `rays` have shape `(batch, 2)`.

```python
from pmgda.batched import weights

alpha = weights(jacobian, losses, rays, shared_size=n_shared, h_tol=0.01, sigma=0.5)
gradient = (alpha.unsqueeze(-1) * jacobian).sum(dim=1)
```

The [full training pipeline](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/scripts/mtl_results/loss_train.py) and [data preparation instructions](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/results/mtl/CPU_BASELINES.md) remain upstream.
