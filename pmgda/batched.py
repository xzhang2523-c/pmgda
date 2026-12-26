"""Batched two-objective PMGDA for LibMOON's VLMOP2 and MTL experiments.

Adapted from scripts/vlmop2_psl/directions.py, scripts/mtl_results/loss_directions.py,
libmoon/util/ray_boundary.py and the PMGDA solver at 1d17f64. See LICENSE.libmoon.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import torch


def ray_band_state(values, preference, tolerance, approximation):
    """Return distance and strict band membership, resolving rounding near the gate.

    The threshold is not widened. Near it, compare squared distances using
    exact rational representations of the input floating-point values. This
    prevents two algebraically equivalent floating-point projections from
    selecting opposite PMGDA branches at the boundary.
    """
    v = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    p = (
        preference.detach().cpu().numpy()
        if isinstance(preference, torch.Tensor)
        else np.asarray(preference)
    )
    if (
        v.ndim != 1
        or p.shape != v.shape
        or len(v) < 2
        or not np.isfinite(v).all()
        or not np.isfinite(p).all()
        or not np.any(p != 0)
    ):
        raise ValueError("Ray gate requires finite matching nonzero vectors")
    if not np.isfinite(tolerance) or tolerance < 0 or not np.isfinite(approximation):
        raise ValueError("Ray gate requires a finite nonnegative tolerance and distance")
    floating = [a.dtype for a in (v, p) if a.dtype.kind == "f"]
    eps = max((np.finfo(dtype).eps for dtype in floating), default=np.finfo(float).eps)
    # This selects arithmetic precision; it does not alter the accepted band.
    scale = max(1.0, float(np.max(np.abs(v))), float(tolerance))
    if abs(float(approximation) - float(tolerance)) > 64 * eps * scale:
        return float(approximation), bool(approximation <= tolerance), False
    f = [Fraction.from_float(float(x)) for x in v]
    r = [Fraction.from_float(float(x)) for x in p]
    numerator = sum(
        (f[i] * r[j] - f[j] * r[i]) ** 2 for i in range(len(f)) for j in range(i + 1, len(f))
    )
    denominator = sum(x * x for x in r)
    threshold = Fraction.from_float(float(tolerance))
    inside = numerator <= threshold * threshold * denominator
    squared = numerator / denominator
    with localcontext() as context:
        context.prec = 80
        distance = (Decimal(squared.numerator) / Decimal(squared.denominator)).sqrt()
    return float(distance), bool(inside), True


def ray_components(losses, prefs):
    """PBI components for a vector or a batch of matching, validated rows."""
    unit = prefs / torch.linalg.vector_norm(prefs, dim=-1, keepdim=True)
    along = losses @ unit if losses.ndim == 1 else (losses * unit).sum(-1)
    distance = torch.linalg.vector_norm(losses - along.unsqueeze(-1) * unit, dim=-1)

    # Normalizing the ray can leave a tiny residual at exact alignment.
    # Differentiating its norm would invent a constraint normal. Select
    # the zero subgradient only for exactly collinear represented inputs.
    with torch.no_grad():
        scale = losses.abs().amax(dim=-1).clamp_min(1)
        near = (distance > 0) & (distance <= 64 * torch.finfo(losses.dtype).eps * scale)
        candidates = torch.nonzero(near.reshape(-1)).flatten().tolist()
    if candidates:
        aligned = torch.zeros_like(distance, dtype=torch.bool)
        for i in candidates:
            _, exact, _ = ray_band_state(
                losses.reshape(-1, losses.shape[-1])[i],
                prefs.reshape(-1, prefs.shape[-1])[i],
                0.0,
                float(distance.detach().reshape(-1)[i]),
            )
            aligned.reshape(-1)[i] = exact
        distance = distance.masked_fill(aligned, 0.0)
    return along, distance


def inner(a, b):
    return np.einsum("...i,...i->...", a, b)


def tangent(j, c):
    # Original two-row tangent projection followed by the minimum-norm
    # convex combination of the two projected gradients.
    x = j.numpy().astype(float)
    x /= np.maximum(abs(x).max((1, 2), keepdims=True), 1.0e-300)
    h = c.numpy().astype(float)
    h /= np.maximum(abs(h).max(1, keepdims=True), 1.0e-300)
    g = inner(h[:, None, :], x.transpose(0, 2, 1))
    n = np.linalg.norm(g, axis=1)
    safe = np.where(n == 0, 1.0, n)
    u = g / safe[:, None]
    proj = x - inner(x, u[:, None, :])[:, :, None] * u[:, None, :]
    d = proj[:, 0] - proj[:, 1]
    den = inner(d, d)
    w = np.divide(-inner(proj[:, 1], d), den, out=np.full(len(den), 0.5), where=den > 0).clip(0, 1)
    mu = np.column_stack([w, 1 - w])
    out = mu - (inner((mu[:, :, None] * x).sum(1), u) / safe)[:, None] * h
    np.testing.assert_allclose(
        (out[:, :, None] * x).sum(1), (mu[:, :, None] * proj).sum(1), atol=1.0e-9, rtol=1.0e-7
    )
    return torch.from_numpy(out).to(j.dtype)


def correct(j, c, sigma):
    # For the correction LP, let w weight the three unit gradients.
    # Maximize min(P[0]w, P[1]w) with w in the triangle cut by P[2]w >= s.
    # A maximum is at a vertex of either half split by P[0]w=P[1]w.
    gh = (c[:, None, :] @ j).squeeze(1)
    g = torch.cat([j, gh[:, None, :]], 1)
    norms = torch.linalg.vector_norm(g, dim=2)
    if (norms[:, 2] <= 0).any():
        raise ArithmeticError("zero gradient outside the constraint band")
    safe = torch.where(norms > 0, norms, torch.ones_like(norms))
    unit = g / safe[:, :, None]
    P = g.numpy().astype(float) @ unit.numpy().astype(float).transpose(0, 2, 1)
    s = sigma * norms[:, 2].numpy().astype(float)
    # Each of the five lines is represented in homogeneous barycentric
    # coordinates. Pairwise intersections include all required vertices.
    basis = np.broadcast_to(np.eye(3), (len(j), 3, 3))
    planes = np.concatenate(
        [basis, (P[:, 2] - s[:, None])[:, None, :], (P[:, 0] - P[:, 1])[:, None, :]], 1
    )
    a, b = np.triu_indices(5, 1)
    v = np.cross(planes[:, a], planes[:, b])
    den = v.sum(2)
    w = np.divide(v, den[:, :, None], where=den[:, :, None] != 0, out=np.zeros_like(v))
    valid = (
        (den != 0)
        & (w.min(2) >= -1.0e-10)
        & (inner(w, P[:, 2, None, :]) >= s[:, None] * (1.0 - 1.0e-10))
    )
    if not valid.any(1).all():
        raise ArithmeticError("empty correction region")
    obj = np.minimum(inner(w, P[:, 0, None, :]), inner(w, P[:, 1, None, :]))
    idx = np.where(valid, obj, -np.inf).argmax(1)
    best = w[np.arange(len(j)), idx].clip(0, 1)
    best /= best.sum(1, keepdims=True)
    weights = torch.from_numpy(best).to(j.dtype)
    scale = weights * torch.where(norms > 0, 1.0 / safe, torch.zeros_like(norms))
    alpha = scale[:, :2] + scale[:, 2:] * c
    direction = (alpha[:, :, None] * j).sum(1)
    target = (weights[:, :, None] * unit).sum(1)
    if (direction - target).abs().max() > 2.0e-6:
        raise ArithmeticError("unstable correction coefficients")
    return alpha


def _weights(j, y, p, tol, sigma):
    f = y.detach().requires_grad_(True)
    _, h = ray_components(f, p)
    c = torch.autograd.grad(h.sum(), f)[0]
    dist = h.detach().numpy()
    inside = dist <= tol
    for i in np.flatnonzero(abs(dist - tol) <= 64 * np.finfo(dist.dtype).eps):
        _, inside[i], _ = ray_band_state(y[i], p[i], tol, float(dist[i]))
    result = torch.empty_like(y)
    if inside.any():
        result[inside] = tangent(j[inside], c[inside])
    if not inside.all():
        result[~inside] = correct(j[~inside], c[~inside], sigma)
    return result, inside


def gram_rows(jac):
    # Lift the two gradients to two coordinates with the same Gram matrix.
    j = jac.double()
    gram = (j @ j.transpose(1, 2)).cpu().numpy()
    values, vectors = np.linalg.eigh(gram)
    return torch.from_numpy(vectors * np.sqrt(values.clip(min=0))[:, None, :])


def weights(jacobian, losses, prefs, *, shared_size=None, h_tol=0.01, sigma=0.95):
    """Return detached coefficients for independent rows of a (B, 2, D) Jacobian.

    Use shared_size for MTL, with shared parameters first. Then combine the
    full gradients (including both heads) with the returned (B, 2) weights.
    The VLMOP2 PSL solver uses the uncompressed Jacobian by default.
    """
    if jacobian.ndim != 3 or jacobian.size(1) != 2 or jacobian.numel() == 0:
        raise ValueError("Expected a nonempty (batch, 2, variables) Jacobian")
    if jacobian.dtype not in (torch.float32, torch.float64):
        raise ValueError("Use a float32 or float64 Jacobian")
    if losses.shape != jacobian.shape[:2] or prefs.shape != losses.shape:
        raise ValueError("Expected matching (batch, 2) loss and preference tensors")
    if (
        not all(x.isfinite().all() for x in (jacobian, losses, prefs))
        or (prefs < 0).any()
        or not prefs.any(dim=1).all()
    ):
        raise ValueError("Inputs must be finite with nonnegative, nonzero preferences")
    if not 0 <= h_tol < float("inf") or not 0 < sigma <= 1:
        raise ValueError("Invalid PMGDA tolerance or sigma")
    j = jacobian.detach()
    if shared_size is not None:
        if not isinstance(shared_size, int) or not 1 <= shared_size <= j.shape[-1]:
            raise ValueError("shared_size must select a nonempty prefix of the parameters")
        j = gram_rows(j[:, :, :shared_size])
    with torch.enable_grad():
        j = j.cpu()
        alpha, _ = _weights(j, losses.detach().to(j), prefs.detach().to(j), h_tol, sigma)
    return alpha.to(jacobian)
