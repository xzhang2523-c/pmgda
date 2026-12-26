"""Batched Adam loop for independent PMGDA trajectories, adapted from LibMOON."""

import math

import torch

from .core import PMGDACore


class PMGDASolver:
    """Optimize one independent point per preference.

    A problem provides n_var and evaluate(x), with optional lbound and ubound.
    Each output row of evaluate must depend only on its corresponding input row.
    """

    def __init__(
        self, problem, prefs, step_size=1e-3, n_epoch=500, *, h_tol=0.01, sigma=0.95
    ):
        if not isinstance(n_epoch, int) or n_epoch < 1:
            raise ValueError("n_epoch must be a positive integer")
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        self.problem = problem
        self.pmgda_core = PMGDACore(problem.n_var, prefs, h_eps=h_tol, sigma=sigma)
        self.step_size = step_size
        self.n_epoch = n_epoch

    def solve(self, x_init: torch.Tensor) -> dict:
        """Return NumPy arrays x, y and y_history, including the last update."""
        core = self.pmgda_core
        if x_init.shape != (core.n_prob, core.n_var):
            raise ValueError("x_init must have shape (n_preferences, n_var)")
        if x_init.dtype not in (torch.float32, torch.float64) or not x_init.isfinite().all():
            raise ValueError("x_init must contain finite float32 or float64 values")
        x = x_init.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=self.step_size)
        lower = getattr(self.problem, "lbound", None)
        upper = getattr(self.problem, "ubound", None)
        if lower is not None:
            lower = torch.as_tensor(lower, dtype=x.dtype, device=x.device)
        if upper is not None:
            upper = torch.as_tensor(upper, dtype=x.dtype, device=x.device)

        history = []
        y = self.problem.evaluate(x)
        if y.shape != (core.n_prob, core.n_obj):
            raise ValueError("evaluate(x) must return (n_preferences, n_objectives)")
        for _ in range(self.n_epoch):
            # Independent rows let one backward pass per objective recover all
            # per-point gradients. autograd.grad never accumulates into x.grad.
            jacobians = torch.stack([
                torch.autograd.grad(y[:, j].sum(), x, retain_graph=j + 1 < core.n_obj)[0]
                for j in range(core.n_obj)
            ], dim=1)
            weights = torch.stack([
                core.get_alpha(jacobians[i], y[i], i) for i in range(core.n_prob)
            ])
            x.grad = (weights[:, :, None] * jacobians).sum(dim=1)
            optimizer.step()
            with torch.no_grad():
                if lower is not None or upper is not None:
                    x.clamp_(min=lower, max=upper)
            y = self.problem.evaluate(x)
            history.append(y.detach().cpu().clone())

        trace = torch.stack(history).numpy()
        return {"x": x.detach().cpu().numpy(), "y": trace[-1], "y_history": trace}
