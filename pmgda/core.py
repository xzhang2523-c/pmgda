"""PMGDA prediction and correction, adapted from LibMOON b43d825.

See LICENSE.libmoon and the upstream source links in README.md.
"""

import math

import numpy as np
import torch
from cvxopt import matrix, solvers
from torch import Tensor


def constraint(losses: Tensor, pref: Tensor) -> Tensor:
    """Perpendicular distance to the preference direction (PBI distance)."""
    direction = (pref / torch.linalg.vector_norm(pref)).double()
    f = losses.double()
    return torch.linalg.vector_norm(f - (f @ direction) * direction)


def _solution(result, like: Tensor) -> Tensor:
    if result["status"] != "optimal":
        raise RuntimeError(f"CVXOPT failed to find an optimum ({result['status']})")
    return like.new_tensor(np.asarray(result["x"]).ravel())


def solve_mgda(jacobian: Tensor) -> Tensor:
    """Predict with the minimum-norm convex combination of objective gradients."""
    m = jacobian.shape[0]
    if m == 2:
        g1, g2 = jacobian
        a, b, c = g1 @ g1, g1 @ g2, g2 @ g2
        # Preserve LibMOON's nearly one-hot weights at the simplex endpoints.
        if b >= a:
            return jacobian.new_tensor([0.999, 0.001])
        if b >= c:
            return jacobian.new_tensor([0.001, 0.999])
        gamma = (c - b) / (a + c - 2 * b)
        return torch.stack((gamma, 1 - gamma))

    gram = (jacobian @ jacobian.T).double().cpu().numpy()
    result = solvers.qp(
        matrix(gram), matrix(0.0, (m, 1)),
        matrix(-np.eye(m)), matrix(0.0, (m, 1)),
        matrix(1.0, (1, m)), matrix(1.0),
        options={"show_progress": False},
    )
    weights = _solution(result, jacobian)
    return weights / weights.sum()


def solve_pmgda(
    jacobian: Tensor, dh_df: Tensor, h_val: float, h_tol: float, sigma: float
) -> Tensor:
    """Return objective weights for a single PMGDA step, given dh/df and df/dx."""
    if h_val < h_tol:
        return solve_mgda(jacobian)

    grad_h = dh_df @ jacobian
    if not grad_h.any():
        # No first-order correction is possible at this point.
        return solve_mgda(jacobian)

    gradients = torch.cat((jacobian, grad_h[None, :]))
    norms = torch.linalg.vector_norm(gradients, dim=1)
    normalized = gradients / (norms[:, None] + 1e-4)
    gram = (gradients @ normalized.T).cpu().numpy()

    # Correction LP (Eq. 20). The variables are simplex weights mu for
    # the m objectives and the constraint, followed by a free scalar t.
    k = gradients.shape[0]
    cost = np.zeros(k + 1)
    cost[-1] = 1
    A = np.zeros((2 * k + 2, k + 1))
    b = np.zeros(2 * k + 2)
    A[:k, :k] = -gram
    A[:k - 1, -1] = -1
    b[k - 1] = -sigma * np.linalg.norm(grad_h.cpu().numpy())
    A[k:2 * k, :k] = -np.eye(k)
    A[-2, :k], A[-1, :k] = 1, -1
    b[-2:] = (1, -1)
    result = solvers.lp(matrix(cost), matrix(A), matrix(b),
                        options={"show_progress": False})
    mu = _solution(result, jacobian)[:-1]

    # Fold the constraint gradient back into the objective weights (Eq. 18).
    # A zero row contributes no direction, regardless of its LP weight.
    scaled = torch.where(norms > 0, mu / norms, 0.0)
    return scaled[:-1] + scaled[-1] * dh_df


class PMGDACore:
    """Compute PMGDA weights for a batch of nonnegative preference vectors."""

    def __init__(self, n_var: int, prefs, *, h_eps: float = 0.01, sigma: float = 0.95):
        prefs = torch.as_tensor(prefs).detach()
        if prefs.ndim != 2 or not len(prefs) or prefs.shape[1] < 2:
            raise ValueError("prefs must have shape (n_preferences, n_objectives >= 2)")
        if not prefs.isfinite().all() or (prefs < 0).any() or not prefs.any(dim=1).all():
            raise ValueError("Each preference must be finite, nonnegative and nonzero")
        if not math.isfinite(h_eps) or h_eps <= 0 or not 0 < sigma < 1:
            raise ValueError("Expected h_eps > 0 and 0 < sigma < 1")
        self.prefs = prefs.clone()
        self.n_prob, self.n_obj = prefs.shape
        self.n_var = n_var
        self.h_eps = h_eps
        self.sigma = sigma

    def get_alpha(self, jacobian: Tensor, losses: Tensor, idx: int) -> Tensor:
        """Combine an (m, n) Jacobian and m losses using preference row idx."""
        if jacobian.shape != (self.n_obj, self.n_var) or losses.shape != (self.n_obj,):
            raise ValueError("Expected jacobian (n_obj, n_var) and losses (n_obj,)")
        if jacobian.dtype not in (torch.float32, torch.float64):
            raise TypeError("Use a float32 or float64 Jacobian")
        jacobian = jacobian.detach()
        if not jacobian.isfinite().all() or not losses.isfinite().all():
            raise ValueError("Losses and gradients must be finite")
        # Differentiate only the small constraint graph, leaving the model
        # graph and any accumulated parameter gradients untouched.
        with torch.enable_grad():
            f = losses.detach().to(jacobian).requires_grad_(True)
            h = constraint(f, self.prefs[idx].to(jacobian))
            (dh_df,) = torch.autograd.grad(h, f)
        return solve_pmgda(jacobian, dh_df, h.item(), self.h_eps, self.sigma)
