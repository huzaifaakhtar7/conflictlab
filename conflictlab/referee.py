"""
The "referee": a small neural network that looks at the current conflict and decides how
to mix the two task gradients.

    features  f = [cos(g1,g2), log(|g1|/|g2|), log rel-progress ratio, mean log progress, t/T]
    output    alpha = sigmoid(referee(f))   in (0, 1)
    direction d = 2 * (alpha * g1 + (1 - alpha) * g2)

Why these features? MGDA's alpha for two tasks is an exact function of the first two:
    alpha_MGDA = (1 - r c) / (r^2 + 1 - 2 r c),   r = |g1|/|g2|,  c = cos
so the referee can represent MGDA exactly, and the loss-progress features give it room to
do better (e.g. help the task that is falling behind).

Training (the "training wheels" idea):
  Phase 1  imitation  : supervised learning to copy MGDA's alpha (DAgger-style states).
  Phase 2  RL         : REINFORCE fine-tuning; reward = mean log-improvement of both tasks
                        over an episode, measured relative to MGDA on the same problem.
Deployment:
  safety check        : if the referee's direction would push some task uphill (first
                        order) while a common descent direction exists, fall back to MGDA.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from .aggregators import Aggregator, MGDAAgg, is_common_descent, min_norm_2
from .problems import DTYPE, QuadraticPair

N_FEATURES = 5


# --------------------------------------------------------------------------
# Features and model
# --------------------------------------------------------------------------
def conflict_features(g1, g2, losses, init_losses, t, T) -> torch.Tensor:
    n1, n2 = float(g1.norm()), float(g2.norm())
    c = float(g1 @ g2 / (n1 * n2)) if n1 > 1e-12 and n2 > 1e-12 else 0.0
    lr = math.log((n1 + 1e-12) / (n2 + 1e-12))
    prog = [math.log(max(float(L), 1e-12) / max(float(L0), 1e-12))
            for L, L0 in zip(losses, init_losses)]
    f = [c, max(-10.0, min(10.0, lr)), max(-10.0, min(10.0, prog[0] - prog[1])),
         max(-20.0, min(0.0, 0.5 * (prog[0] + prog[1]))) / 10.0, t / max(T, 1)]
    return torch.tensor(f, dtype=torch.float32)


class Referee(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEATURES, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def forward(self, f):          # returns the logit of alpha
        return self.net(f).squeeze(-1)

    def alpha(self, f) -> float:
        with torch.no_grad():
            return float(torch.sigmoid(self(f)))


class RefereeAgg(Aggregator):
    """Use a trained referee inside the normal training loop (2 tasks)."""

    def __init__(self, model: Referee, safety=True, name=None):
        self.model = model
        self.safety = safety
        self.mgda = MGDAAgg()
        self.name = name or ("referee+safety" if safety else "referee")
        self.fallbacks = 0

    def reset(self):
        self.fallbacks = 0

    def __call__(self, G, ctx):
        g1, g2 = G[0], G[1]
        f = conflict_features(g1, g2, ctx["losses"], ctx["init_losses"], ctx["t"], ctx["T"])
        a = self.model.alpha(f)
        d = 2 * (a * g1 + (1 - a) * g2)
        if self.safety and not is_common_descent(G, d):
            dm, info = self.mgda(G, ctx)
            if is_common_descent(G, dm):          # a common descent direction exists
                self.fallbacks += 1
                return dm, {"alpha": info["alpha"], "fallback": True}
        return d, {"alpha": a, "fallback": False}


# --------------------------------------------------------------------------
# Fast episodes on random quadratics (analytic gradients, no autograd)
# --------------------------------------------------------------------------
class QuadEnv:
    """Pre-computes Hessians so one gradient step is two mat-vecs."""

    def __init__(self, prob: QuadraticPair, steps=50):
        self.H = [2 * s * A.T @ A / prob.dim for A, s in zip(prob.A, prob.s)]
        self.c = prob.c
        self.w0 = prob.w.detach().clone()
        self.steps = steps
        self.lr = 0.5 / prob.max_curvature()

    def loss(self, w):
        return [0.5 * float((w - c) @ H @ (w - c)) for H, c in zip(self.H, self.c)]

    def grads(self, w):
        return [H @ (w - c) for H, c in zip(self.H, self.c)]


def run_episode(env: QuadEnv, policy, record=None):
    """
    policy(g1, g2, losses, L0, t, T) -> (alpha, logprob or None)
    Returns reward = -mean_i log(L_i(T) / L_i(0)) and the list of log-probs.
    """
    w = env.w0.clone()
    L0 = env.loss(w)
    logps = []
    for t in range(env.steps):
        g1, g2 = env.grads(w)
        L = env.loss(w)
        a, lp = policy(g1, g2, L, L0, t, env.steps)
        if record is not None:
            record.append((conflict_features(g1, g2, L, L0, t, env.steps),
                           min_norm_2(g1, g2)))
        if lp is not None:
            logps.append(lp)
        w = w - env.lr * 2 * (a * g1 + (1 - a) * g2)
    LT = env.loss(w)
    R = -float(np.mean([math.log(max(lt, 1e-10) / max(l0, 1e-10)) for lt, l0 in zip(LT, L0)]))
    return R, logps


def mgda_policy(g1, g2, *_):
    return min_norm_2(g1, g2), None


def sum_policy(*_):
    return 0.5, None


def referee_policy(model: Referee, sigma=0.0):
    def pol(g1, g2, L, L0, t, T):
        f = conflict_features(g1, g2, L, L0, t, T)
        z = model(f)
        if sigma <= 0:
            return float(torch.sigmoid(z.detach())), None
        eps = torch.randn(())
        a_logit = z.detach() + sigma * eps
        logp = -0.5 * ((a_logit - z) / sigma) ** 2      # Gaussian log-prob (up to const)
        return float(torch.sigmoid(a_logit)), logp
    return pol


def sample_env(gen, steps=50, dim=10):
    return QuadEnv(QuadraticPair.random(gen, dim=dim), steps=steps)


# --------------------------------------------------------------------------
# Phase 1: imitation of MGDA
# --------------------------------------------------------------------------
def train_imitation(model: Referee, n_problems=300, rounds=2, epochs=200, seed=0,
                    steps=50, log=print):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    X, Y = [], []
    for r in range(rounds):
        # round 0 visits states MGDA visits; later rounds visit states the referee visits
        # (DAgger) but are always labelled with MGDA's alpha.
        for _ in range(n_problems):
            env = sample_env(gen, steps)
            rec = []
            pol = mgda_policy if r == 0 else referee_policy(model)
            run_episode(env, pol, record=rec)
            X += [f for f, _ in rec]; Y += [y for _, y in rec]
        Xt = torch.stack(X); Yt = torch.tensor(Y, dtype=torch.float32).clamp(0.01, 0.99)
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 512):
                idx = perm[i:i + 512]
                loss = nn.functional.binary_cross_entropy_with_logits(model(Xt[idx]), Yt[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            mae = float((torch.sigmoid(model(Xt)) - Yt).abs().mean())
        log(f"[imitation] round {r + 1}/{rounds}: {len(Xt)} states, |alpha - alpha_MGDA| = {mae:.4f}")
    return model


# --------------------------------------------------------------------------
# Phase 2: REINFORCE fine-tuning
# --------------------------------------------------------------------------
def train_rl(model: Referee, updates=300, batch=16, sigma=0.5, lr=1e-2, seed=1, steps=50,
             log=print, log_every=25):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve = []
    t0 = time.time()
    for u in range(updates):
        advs, lps = [], []
        for _ in range(batch):
            env = sample_env(gen, steps)
            R_base, _ = run_episode(env, mgda_policy)
            R, logp = run_episode(env, referee_policy(model, sigma))
            advs.append(R - R_base)
            lps.append(torch.stack(logp).sum())
        A = torch.tensor(advs)
        A_n = (A - A.mean()) / (A.std() + 1e-8)
        loss = -(A_n * torch.stack(lps)).mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        curve.append(float(A.mean()))
        if (u + 1) % log_every == 0:
            log(f"[rl] update {u + 1}/{updates}: mean advantage over MGDA "
                f"(last {log_every}) = {np.mean(curve[-log_every:]):+.4f}  ({time.time() - t0:.0f}s)")
    return model, curve


def save(model: Referee, path):
    torch.save(model.state_dict(), path)


def load(path, hidden=32) -> Referee:
    m = Referee(hidden)
    m.load_state_dict(torch.load(path))
    return m
