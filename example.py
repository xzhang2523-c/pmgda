"""Run standalone PMGDA on three preference rays for LibMOON's VLMOP1."""

import math

import numpy as np
import torch

from pmgda import PMGDASolver


class VLMOP1:
    """Two quadratic objectives adapted from LibMOON's vlmop.py."""

    n_var = 10
    lbound = -1.0
    ubound = 1.0

    def evaluate(self, x):
        offset = 1 / math.sqrt(self.n_var)
        f1 = torch.linalg.vector_norm(x - offset, dim=1).square() / 4
        f2 = torch.linalg.vector_norm(x + offset, dim=1).square() / 4
        return torch.stack((f1, f2), dim=1)


def main():
    prefs = torch.tensor([[1., 4.], [1., 1.], [4., 1.]])
    x0 = torch.tensor([[0.25, -0.25] * 5]).repeat(len(prefs), 1)
    solver = PMGDASolver(VLMOP1(), prefs, step_size=0.005, n_epoch=200)
    objectives = solver.solve(x0)["y"]

    print("Preference       f1       f2")
    for (a, b), (f1, f2) in zip(prefs.tolist(), objectives):
        print(f"    {a:g}:{b:g}       {f1:.4f}   {f2:.4f}")

    # On this front sqrt(f1) + sqrt(f2) = 1. Intersect each ray with it.
    roots = np.sqrt(prefs.numpy())
    expected = (roots / roots.sum(axis=1, keepdims=True)) ** 2
    np.testing.assert_allclose(objectives, expected, atol=0.035, rtol=0)


if __name__ == "__main__":
    main()
