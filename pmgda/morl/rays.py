"""Six uniformly spaced angles on the PG-MORL fronts, one grid per task."""

import math

TASKS = ("Ant", "HalfCheetah")
# Red marker centers in the Ours row, Xu et al., Supplementary Fig. 9.
ENDPOINTS = {
    "Ant": ((872.52, 2777.41), (2680.61, 1137.40)),
    "HalfCheetah": ((500.35, 2499.74), (2452.61, 1483.18)),
}
COUNT = 6


def angles(task):
    left, right = (math.atan2(y, x) for x, y in ENDPOINTS[task])
    return tuple(left + i * (right - left) / (COUNT - 1) for i in range(COUNT))


def rays(task):
    return tuple(
        (math.cos(t) / (math.cos(t) + math.sin(t)), math.sin(t) / (math.cos(t) + math.sin(t)))
        for t in angles(task)
    )


RAYS = {task: rays(task) for task in TASKS}

EVALUATIONS = 10
UPDATES = 640
STEPS = 256
ENVS = 8
BATCH = STEPS * ENVS
STEP_SIZE = 0.0002
SIGMA = 0.1
