"""
Training loop that works with any Problem and any Aggregator, and logs the quantities a
gradient-conflict study needs: per-task losses, cosine between task gradients, gradient
norm ratio, the aggregator's alpha, and how often the final direction was NOT a common
descent direction (i.e. some task was pushed uphill, to first order).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .aggregators import cosine, pushes_uphill
from .problems import Problem


def task_gradients(losses, params) -> torch.Tensor:
    """Row i = flattened gradient of losses[i] w.r.t. params. Shape (k, n)."""
    rows = []
    for i, L in enumerate(losses):
        gs = torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)
        rows.append(torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                               for g, p in zip(gs, params)]))
    return torch.stack(rows)


def assign_flat_grad(params, flat):
    i = 0
    for p in params:
        n = p.numel()
        p.grad = flat[i:i + n].view_as(p).clone()
        i += n


def train(problem: Problem, aggregator, steps=500, lr=0.05, optimizer="sgd",
          log_every=1, track_params=False):
    shared = problem.shared_params()
    specific = problem.specific_params()
    all_params = shared + specific
    opt = (torch.optim.Adam(all_params, lr=lr) if optimizer == "adam"
           else torch.optim.SGD(all_params, lr=lr))
    aggregator.reset()

    hist = {"loss": [], "cos": [], "norm_ratio": [], "alpha": [], "uphill": [], "step": [],
            "params": []}
    init_losses = None
    for t in range(steps):
        opt.zero_grad()
        losses = problem.losses()
        Lvec = torch.stack([L.detach() for L in losses])
        if init_losses is None:
            init_losses = Lvec.clone()
        if not all(math.isfinite(float(x)) for x in Lvec):
            hist["diverged"] = True
            break

        G = task_gradients(losses, shared)
        ctx = {"losses": Lvec, "init_losses": init_losses, "t": t, "T": steps}
        d, info = aggregator(G, ctx)
        assign_flat_grad(shared, d)

        if specific:  # each head only depends on its own task -> plain sum is exact
            total = sum(losses)
            gs = torch.autograd.grad(total, specific, allow_unused=True)
            for p, g in zip(specific, gs):
                p.grad = torch.zeros_like(p) if g is None else g

        if t % log_every == 0:
            hist["step"].append(t)
            hist["loss"].append(Lvec.tolist())
            hist["cos"].append(cosine(G[0], G[1]) if G.shape[0] >= 2 else 1.0)
            n0, n1 = float(G[0].norm()), float(G[1].norm())
            hist["norm_ratio"].append(n0 / (n1 + 1e-12))
            hist["alpha"].append(info.get("alpha", float("nan")))
            hist["uphill"].append(pushes_uphill(G, d))
            if track_params:
                hist["params"].append(torch.cat([p.detach().reshape(-1) for p in shared]).tolist())
        opt.step()

    # (no torch.no_grad here: PINN losses need autograd for u'')
    final = ([float(L.detach()) for L in problem.losses()] if not hist.get("diverged")
             else [math.inf] * 2)
    hist["final_loss"] = final
    hist["init_loss"] = init_losses.tolist()
    hist["eval"] = problem.evaluate()
    hist["aggregator"] = aggregator.name
    hist["problem"] = problem.name
    return hist


def summarize(hist) -> dict:
    """Scale-free summary numbers used throughout the experiments."""
    L0 = np.array(hist["init_loss"]); LT = np.array(hist["final_loss"])
    ratio = np.clip(LT, 1e-12, None) / np.clip(L0, 1e-12, None)
    cos = np.array(hist["cos"])
    return {
        "aggregator": hist["aggregator"],
        "problem": hist["problem"],
        "final_L1": LT[0], "final_L2": LT[1],
        # mean log-improvement: -mean_i log(L_i(T)/L_i(0)). Higher is better, scale-free,
        # and punishes any task that is left behind.
        "log_improvement": float(-np.log(ratio).mean()),
        "worst_ratio": float(ratio.max()),
        "conflict_rate": float((cos < 0).mean()) if len(cos) else 0.0,
        "uphill_rate": float(np.mean(hist["uphill"])) if hist["uphill"] else 0.0,
        **hist["eval"],
    }
