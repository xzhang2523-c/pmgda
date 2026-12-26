import unittest

import numpy as np
import torch

from example import VLMOP1
from pmgda import PMGDACore, PMGDASolver


class CoreTests(unittest.TestCase):
    def test_libmoon_weights(self):
        # Reference PMGDACore.get_alpha outputs from LibMOON b43d825.
        # Each Jacobian is exercised both on and off the preference ray.
        two = [[1, 0], [0, 2]]
        three = [[1, 0, 1], [0, 2, 1], [1, 1, 0]]
        cases = [
            (two, [1, 1], [0.8, 0.2]),
            (two, [2, 1], [0.49715212, -0.40681255]),
            (three, [2, 2, 2], [0.5, 0.00022963, 0.49977037]),
            (three, [1, 3, 2], [-0.33553612, 0.44721359, 0.0]),
        ]
        for rows, values, expected in cases:
            with self.subTest(losses=values):
                jacobian = torch.tensor(rows, dtype=torch.float32)
                losses = torch.tensor(values, dtype=torch.float32, requires_grad=True)
                core = PMGDACore(jacobian.shape[1], torch.ones(1, len(values)))
                alpha = core.get_alpha(jacobian, losses, 0)
                torch.testing.assert_close(alpha, torch.tensor(expected), atol=2e-6, rtol=2e-6)
                self.assertFalse(alpha.requires_grad)
                self.assertIsNone(losses.grad)

    def test_preference_scaling_and_tolerance(self):
        jacobian = torch.diag(torch.tensor([1., 2.], dtype=torch.float64))
        losses = torch.tensor([2., 1.], dtype=torch.float64)
        core = PMGDACore(2, [[1, 1], [4, 4]])
        alpha = core.get_alpha(jacobian, losses, 0)
        torch.testing.assert_close(alpha, core.get_alpha(jacobian, losses, 1))
        self.assertLess(alpha[1], 0)
        relaxed = PMGDACore(2, [[1, 1]], h_eps=1.)
        torch.testing.assert_close(
            relaxed.get_alpha(jacobian, losses, 0), losses.new_tensor([0.8, 0.2])
        )

    def test_invalid_inputs(self):
        for prefs in ([[0., 0.]], [[-1., 2.]], [[float("nan"), 1.]], [1., 1.]):
            with self.subTest(prefs=prefs), self.assertRaises(ValueError):
                PMGDACore(2, prefs)
        with self.assertRaises(ValueError):
            PMGDACore(2, [[1., 1.]]).get_alpha(torch.eye(3), torch.ones(2), 0)

    def test_stationary_and_zero_gradients(self):
        core = PMGDACore(2, [[1, 1]])
        for jacobian in (torch.zeros(2, 2), torch.diag(torch.tensor([1., 0.]))):
            alpha = core.get_alpha(jacobian, torch.tensor([2., 1.]), 0)
            self.assertTrue(alpha.isfinite().all())


class SolverTests(unittest.TestCase):
    def test_vlmop1_convergence_and_consistent_outputs(self):
        problem = VLMOP1()
        prefs = [[1, 4], [1, 1], [4, 1]]
        initial = torch.tensor([[0.25, -0.25] * 5] * 3)
        x0 = initial.clone()
        solver = PMGDASolver(problem, prefs, step_size=0.005, n_epoch=200)
        result = solver.solve(x0)
        torch.testing.assert_close(x0, initial)
        self.assertEqual(result["y_history"].shape, (200, 3, 2))
        np.testing.assert_array_equal(result["y"], result["y_history"][-1])
        np.testing.assert_allclose(result["y"], problem.evaluate(torch.from_numpy(result["x"])))
        target = [[1/9, 4/9], [1/4, 1/4], [4/9, 1/9]]
        np.testing.assert_allclose(result["y"], target, atol=0.035, rtol=0)

    def test_batch_independence_and_box_constraints(self):
        class Quadratics:
            n_var = 1
            lbound, ubound = -0.1, 0.1

            def evaluate(self, x):
                return torch.cat(((x - 1).square(), (x + 1).square()), dim=1)

        def run(prefs):
            solver = PMGDASolver(Quadratics(), prefs, step_size=0.2, n_epoch=4)
            return solver.solve(torch.zeros(len(prefs), 1, dtype=torch.float64))

        batched = run([[1, 4], [4, 1]])
        np.testing.assert_allclose(batched["x"], [[0.1], [-0.1]])
        np.testing.assert_allclose(batched["y_history"][:, :1], run([[1, 4]])["y_history"])


if __name__ == "__main__":
    unittest.main()
