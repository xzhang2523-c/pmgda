# MO-Ant and MO-HalfCheetah

[MO-Ant](#mo-ant) · [MO-HalfCheetah](#mo-halfcheetah) · [Verify the results](#verify-the-results) · [Train and replay](#train-and-replay) · [Earlier three-task experiment](three-task/)

The [fixed-step LibMOON experiment](https://github.com/xzhang2523-c/libmoon/tree/1d17f64f82a77e8cc9d8d1bcb5c3af2f3a0e2aaa/results/morl) compares linear scalarization (LS), modified Tchebycheff (mTche) and PMGDA. The same six preference directions are used across methods within a task. Both undiscounted episode returns are maximized.

![Mean returns with one sample standard deviation over six training seeds](figures/returns.png)

[Vector PDF](figures/returns.pdf) · [Returns per ray](data/comparison/by-ray.csv) · [Metrics per seed](data/comparison/by-seed.csv) · [2,160 main evaluation episodes](data/comparison/episodes.csv)

## MO-Ant

| Method | Mean HV ± SD ↑ | Mean angular error ↓ | HV relative to LS |
|:--|--:|--:|--:|
| LS | 4,962,712 ± 182,820 | 2.39° | 100.00% |
| mTche | 4,334,692 ± 163,952 | 0.84° | 87.35% |
| **PMGDA (σ = 0.1)** | **4,832,577 ± 169,380** | **1.64°** | **97.38%** |

PMGDA has 11.49% more mean HV than mTche. It exceeds LS on two of the six paired seeds. The best method depends on whether coverage or alignment matters more.

The [Ant environment](../../pmgda/morl/environment.py) measures the torso's velocity along the x and y axes. Each objective adds 1 and subtracts half the squared norm of the applied action at every step. The episode lasts up to 500 steps.

Each cell lists **L₁ first, L₂ second**, with mean ± sample standard deviation across six seeds. Ray IDs in these tables, the training CLI and the raw JSON start at 0. The CSV `ray` column starts at 1.

| Ray ID | Angle | Weights | LS | mTche | PMGDA |
|--:|--:|:--|--:|--:|--:|
| 0 | 72.56° | (0.2391, 0.7609) | 899.82 ± 38.03<br>2442.28 ± 45.62 | 769.17 ± 60.32<br>2257.14 ± 202.90 | 857.43 ± 60.39<br>2334.33 ± 169.33 |
| 1 | 62.65° | (0.3409, 0.6591) | 1311.17 ± 55.47<br>2324.91 ± 55.10 | 1169.30 ± 49.80<br>2191.63 ± 118.01 | 1204.96 ± 46.12<br>2253.81 ± 62.00 |
| 2 | 52.73° | (0.4321, 0.5679) | 1613.82 ± 102.34<br>2099.60 ± 95.99 | 1493.56 ± 107.75<br>1942.23 ± 129.59 | 1579.06 ± 49.60<br>2138.67 ± 69.55 |
| 3 | 42.82° | (0.5190, 0.4810) | 1937.74 ± 123.98<br>1852.00 ± 153.31 | 1770.67 ± 129.00<br>1623.12 ± 111.11 | 1938.42 ± 64.30<br>1864.03 ± 93.07 |
| 4 | 32.91° | (0.6071, 0.3929) | 2187.40 ± 69.24<br>1539.80 ± 91.14 | 2022.40 ± 173.56<br>1336.57 ± 114.12 | 2192.71 ± 79.64<br>1452.33 ± 54.57 |
| 5 | 22.99° | (0.7021, 0.2979) | 2350.73 ± 114.81<br>1144.08 ± 48.12 | 2195.93 ± 123.81<br>991.48 ± 37.84 | 2343.57 ± 69.05<br>1083.41 ± 26.54 |

## MO-HalfCheetah

| Method | Mean HV ± SD ↑ | Mean angular error ↓ | HV relative to LS |
|:--|--:|--:|--:|
| LS | 5,662,667 ± 26,482 | 11.08° | 100.00% |
| mTche | 5,659,655 ± 41,124 | 0.12° | 99.95% |
| **PMGDA (σ = 0.1)** | **5,734,623 ± 48,272** | **1.33°** | **101.27%** |

PMGDA exceeds LS on all six paired seeds. The first reward is forward velocity capped at 4, plus 1. The second is 5 minus the squared norm of the applied action. Each cell follows the same L₁, L₂ order as Ant.

| Ray ID | Angle | Weights | LS | mTche | PMGDA |
|--:|--:|:--|--:|--:|--:|
| 0 | 78.68° | (0.1668, 0.8332) | 901.90 ± 505.45<br>2455.32 ± 52.23 | 500.46 ± 0.24<br>2498.97 ± 0.38 | 557.20 ± 84.39<br>2485.95 ± 15.77 |
| 1 | 69.18° | (0.2755, 0.7245) | 2112.49 ± 42.12<br>2278.11 ± 8.18 | 939.44 ± 10.21<br>2445.46 ± 0.82 | 935.96 ± 24.00<br>2446.35 ± 3.02 |
| 2 | 59.67° | (0.3691, 0.6309) | 2354.50 ± 133.82<br>2117.18 ± 22.14 | 1411.91 ± 1.49<br>2407.22 ± 1.92 | 1424.73 ± 21.93<br>2408.05 ± 3.41 |
| 3 | 50.17° | (0.4548, 0.5452) | 2439.89 ± 2.56<br>2117.84 ± 18.06 | 1880.16 ± 21.94<br>2257.19 ± 23.93 | 1895.61 ± 13.25<br>2305.82 ± 12.72 |
| 4 | 40.67° | (0.5379, 0.4621) | 2443.07 ± 0.93<br>2097.77 ± 28.28 | 2388.34 ± 42.00<br>2055.55 ± 34.35 | 2396.15 ± 54.32<br>2136.12 ± 33.48 |
| 5 | 31.16° | (0.6232, 0.3768) | 2446.69 ± 2.11<br>2058.76 ± 29.99 | 2451.46 ± 0.88<br>1501.87 ± 6.51 | 2450.95 ± 1.46<br>1754.23 ± 170.15 |

## Verify the results

From the repository root, run the following command with Python 3.10 or newer. It uses the standard library and reads archived JSON directly, without running any code from the ZIP.

```sh
python scripts/verify_morl.py
```

The [verification script](../../scripts/verify_morl.py) checks the archive hash, matches 6,480 evaluations against the CSV files, and recomputes the by-ray summaries, per-seed scores and validation ranking.

1. Each policy contributes ten deterministic evaluations at updates 631–640. Average the two return coordinates within each policy.
2. Compute hypervolume (HV) separately for each seed from the six mean return pairs. HV is the union area of the rectangles from (0, 0) to positive return pairs. The angle error is the mean absolute angle between those pairs and their requested directions.
3. Average scores across training seeds 0–5. The reported SD is the sample standard deviation. Relative HV divides the method's mean HV by the mean LS HV.

### Selecting σ

The search identified **σ = 0.1**.

[Validation plot](figures/validation.png) · [Search table](data/sigma-search.csv) · [Small σ values](figures/small-sigmas.png) · [Near-zero comparison](figures/near-zero.png) · [PDF](figures/near-zero.pdf)

[All evaluations](data/episodes.csv) · [All directions](data/by-ray.csv) · [All scores](data/by-seed.csv) · [Original reproduction archive](reproduction.zip)

The archive includes 288 validation records, 144 test records and 216 fixed-step reference records. The [earlier three-task study](three-task/) used a different training schedule.

## Train and replay

Run from the repo root with Python 3.12. The optional dependencies install Gymnasium 1.2.3 and MuJoCo 3.3.7. The Ant and HalfCheetah XML files are included. Simulation runs on CPU.

```sh
python -m pip install ".[morl]"
python -m pmgda.morl.train --task Ant --method pmgda --ray 0 --seed 0 --updates 2 --output runs/ant-check
python -m pmgda.morl.replay --runs runs/ant-check
```

This short run checks the pipeline. To train one policy with the full budget, omit `--updates 2` and use a new output directory.

```sh
python -m pmgda.morl.train --task Ant --method pmgda --ray 0 --seed 0 --output runs/ant-pmgda
python -m pmgda.morl.replay --runs runs/ant-pmgda
```

- Use `--task Ant` or `--task HalfCheetah` and `--method pmgda`, `--method mtche` or `--method ls`. For the main comparison, run each combination of ray and seed from 0 to 5. Keep methods and σ settings in different directories.
- The [preference grid](../../pmgda/morl/rays.py) uses six equally spaced angles between the estimated endpoints of each PG-MORL front. The [trainer](../../pmgda/morl/train.py) uses 640 PPO updates, 8 environments and 256 transitions per environment per update. This gives 1,310,720 training transitions per policy. Adam's step size stays at 0.0002.
- [PMGDA](../../pmgda/morl/direction.py) estimates alignment using a separate deterministic episode. Within 1% of the return norm it predicts along the tangent. Outside that band it enforces the σ correction. Two actor gradients determine how to mix the raw advantages before [PPO clipping](../../pmgda/morl/ppo.py). The decision episode supplies no training samples.
- Each run writes a JSON record and a matching NPZ file with model weights and normalization statistics. [Replay](../../pmgda/morl/replay.py) checks the final deterministic episode against the saved record. The upstream archive contains evaluation histories without policy weights. Retraining can vary across hardware and PyTorch versions.

The fixed-step training code was adapted from `scripts/morl_results/train.py` **inside** [reproduction.zip](reproduction.zip). The ZIP also includes the upstream plotting scripts. To regenerate the figures, extract it into a fresh folder, install NumPy, PyTorch and Matplotlib there and run `python draw.py . report` from that folder.

Archive SHA-256: `3a87b97fcbb59bfb5c38a4c8be281c52231d57afa9a58e9785c88fc814048e27`.
