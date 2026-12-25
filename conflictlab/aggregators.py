"""
Gradient aggregators: ways to turn k task gradients into one update direction.

Every aggregator takes
    G   : tensor of shape (k, n)   -- row i is the gradient of task loss L_i
    ctx : dict with optional keys
          'losses'      (k,) current task losses
          'init_losses' (k,) task losses at step 0
          't', 'T'      current step and total steps
and returns
    d    : tensor of shape (n,)    -- the direction to *descend* along (w <- w - lr * d)
    info : dict                    -- anything worth logging (e.g. alpha)

Math reminders (first-order Taylor):  L_i(w - lr*d) ~= L_i(w) - lr * (g_i . d)
  -> task i decreases iff g_i . d > 0.
  -> two tasks "conflict" iff g_1 . g_2 < 0  (cosine < 0).
"""
from __future__ import annotations

import math

import torch

EPS = 1e-12


# --------------------------------------------------------------------------
# Small math helpers
# --------------------------------------------------------------------------
def cosine(g1: torch.Tensor, g2: torch.Tensor) -> float:
    n1, n2 = g1.norm(), g2.norm()
    if n1 < EPS or n2 < EPS:
        return 0.0
    return float(g1 @ g2 / (n1 * n2))


def pairwise_cosines(G: torch.Tensor) -> torch.Tensor:
    Gn = G / (G.norm(dim=1, keepdim=True) + EPS)
    return Gn @ Gn.T


def is_common_descent(G: torch.Tensor, d: torch.Tensor, tol: float = 0.0) -> bool:
    """True if d decreases every task to first order:  g_i . d > tol for all i."""
    return bool(((G @ d) > tol).all())


def pushes_uphill(G: torch.Tensor, d: torch.Tensor, rel_tol: float = 1e-6,
                  abs_tol: float = 1e-10) -> bool:
    """True if some task gets worse to first order: g_i . d < 0 (beyond round-off)."""
    scale = G.norm(dim=1) * d.norm()
    return bool(((G @ d) < -(rel_tol * scale + abs_tol)).any())


def min_norm_2(g1: torch.Tensor, g2: torch.Tensor) -> float:
    """
    Closed-form solution of  min_{a in [0,1]} || a*g1 + (1-a)*g2 ||^2.
        a* = ((g2 - g1) . g2) / ||g1 - g2||^2 , clipped to [0, 1]
    """
    diff = g1 - g2
    denom = float(diff @ diff)
    if denom < EPS:
        return 0.5
    a = float((g2 - g1) @ g2) / denom
    return min(1.0, max(0.0, a))


def project_simplex(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection onto {x >= 0, sum x = 1} (Duchi et al., 2008)."""
    u, _ = torch.sort(v, descending=True)
    css = torch.cumsum(u, 0) - 1
    idx = torch.arange(1, len(v) + 1, dtype=v.dtype)
    rho = int(torch.nonzero(u - css / idx > 0).max())
    theta = css[rho] / (rho + 1)
    return torch.clamp(v - theta, min=0)


def min_norm_k(G: torch.Tensor, iters: int = 2000, tol: float = 1e-12) -> torch.Tensor:
    """
    min_{lambda in simplex} || G^T lambda ||^2  (MGDA's sub-problem, Sener & Koltun 2018),
    solved with accelerated projected gradient on the tiny k x k Gram matrix.
    Returns lambda of shape (k,).
    """
    k = G.shape[0]
    if k == 2:
        a = min_norm_2(G[0], G[1])
        return torch.tensor([a, 1 - a], dtype=G.dtype)
    M = G @ G.T
    L = float(torch.linalg.eigvalsh(M).max()) + EPS
    lam = torch.full((k,), 1.0 / k, dtype=G.dtype)
    y, t = lam.clone(), 1.0
    for _ in range(iters):
        new = project_simplex(y - (M @ y) / L)
        t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
        y = new + (t - 1) / t_new * (new - lam)
        if (new - lam).abs().sum() < tol:
            lam = new
            break
        lam, t = new, t_new
    return lam


# --------------------------------------------------------------------------
# Aggregators
# --------------------------------------------------------------------------
class Aggregator:
    name = "base"

    def reset(self):
        pass

    def __call__(self, G: torch.Tensor, ctx: dict):
        raise NotImplementedError


class SumAgg(Aggregator):
    """Unitary scalarization: d = sum_i g_i. Surprisingly strong baseline (Kurin et al. 2022)."""
    name = "sum"

    def __call__(self, G, ctx):
        return G.sum(0), {}


class WeightedAgg(Aggregator):
    """
    Fixed weights. For 2 tasks, beta weights task 2:  d = (1-beta) g1 + beta g2  (times 2 so
    beta=0.5 matches SumAgg's step size).
    """

    def __init__(self, beta: float | None = None, weights=None):
        if weights is None:
            weights = [1 - beta, beta]
        self.w = torch.tensor(weights, dtype=torch.float64)
        self.w = self.w / self.w.sum() * len(weights)
        self.name = f"weighted({','.join(f'{x:.2f}' for x in weights)})"

    def __call__(self, G, ctx):
        return (self.w.to(G.dtype)[:, None] * G).sum(0), {"alpha": float(self.w[0] / self.w.sum())}


class NormalizedAgg(Aggregator):
    """
    Equalise gradient sizes:  d = sum_i g_i / ||g_i||,  rescaled by the mean norm so the
    step size stays comparable. (Core idea behind GradNorm-style balancing.)
    """
    name = "normalized"

    def __init__(self, rescale: bool = True):
        self.rescale = rescale

    def __call__(self, G, ctx):
        norms = G.norm(dim=1, keepdim=True)
        d = (G / (norms + EPS)).sum(0)
        if self.rescale:
            d = d * norms.mean()
        return d, {}


class PCGradAgg(Aggregator):
    """
    PCGrad (Yu et al., 2020): for each task i, remove from g_i the component that points
    against every conflicting g_j:
        g_i <- g_i - (g_i . g_j / ||g_j||^2) g_j      if g_i . g_j < 0
    then sum the projected gradients.
    """
    name = "pcgrad"

    def __init__(self, seed: int = 0):
        self.gen = torch.Generator().manual_seed(seed)

    def __call__(self, G, ctx):
        k = G.shape[0]
        out = G.clone()
        n_proj = 0
        for i in range(k):
            gi = out[i]
            order = torch.randperm(k, generator=self.gen).tolist()
            for j in order:
                if j == i:
                    continue
                gj = G[j]
                dot = gi @ gj
                if dot < 0:
                    gi = gi - dot / (gj @ gj + EPS) * gj
                    n_proj += 1
            out[i] = gi
        return out.sum(0), {"projections": n_proj}


class MGDAAgg(Aggregator):
    """
    MGDA (Desideri 2012; Sener & Koltun 2018): the minimum-norm point in the convex hull of
    the task gradients. If it is non-zero it is a common descent direction (every task
    decreases); if it is zero we are Pareto-stationary.
    Multiplied by k so its scale is comparable to SumAgg when gradients agree.
    """
    name = "mgda"

    def __init__(self, scale_by_k: bool = True):
        self.scale_by_k = scale_by_k

    def __call__(self, G, ctx):
        lam = min_norm_k(G)
        d = (lam.to(G.dtype)[:, None] * G).sum(0)
        if self.scale_by_k:
            d = d * G.shape[0]
        return d, {"alpha": float(lam[0]), "lambda": lam.tolist()}


class ClippedMGDAAgg(Aggregator):
    """
    MGDA whose weight is kept inside [eps, 1 - eps] (2 tasks): it can lean towards one task
    but never drop the other completely. Added after experiment 4 suggested that MGDA's
    failure on PINNs comes from alpha saturating at 0 or 1.
    """

    def __init__(self, eps: float = 0.01):
        self.eps = eps
        self.name = f"mgda-clip({eps:g})"

    def __call__(self, G, ctx):
        a = min(1 - self.eps, max(self.eps, min_norm_2(G[0], G[1])))
        return 2 * (a * G[0] + (1 - a) * G[1]), {"alpha": a}


def make_baselines(seed: int = 0, betas=(0.25, 0.5, 0.75)):
    """The standard comparison set used in the experiments."""
    aggs = [SumAgg(), NormalizedAgg(), PCGradAgg(seed), MGDAAgg()]
    aggs += [WeightedAgg(beta=b) for b in betas if abs(b - 0.5) > 1e-9]
    return aggs
