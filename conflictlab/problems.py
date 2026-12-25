"""
Multi-objective training problems.

A Problem owns some parameters and returns a list of k task losses.
  shared_params()   -> parameters every task uses (this is where conflicts live)
  specific_params() -> parameters only one task uses (e.g. task heads); may be empty
  losses()          -> list of k scalar tensors
  evaluate()        -> dict of extra metrics (e.g. test error)

Three families:
  1. QuadraticPair      : two convex bowls. Fully controllable conflict + imbalance.
                          'aligned=True' -> both bowls share a minimum (conflict is only
                          on the *path*, no true trade-off); otherwise a true trade-off.
  2. MultiTaskRegression: a small shared network with two heads on synthetic data whose
                          task relatedness rho and scale imbalance are controllable.
  3. PoissonPINN        : physics-informed net for u'' = f on [0,1]. Physics loss and
                          boundary loss conflict on the way, but the exact solution makes
                          both zero -> no true trade-off.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

DTYPE = torch.float64


class Problem:
    name = "problem"
    k = 2

    def shared_params(self):
        raise NotImplementedError

    def specific_params(self):
        return []

    def losses(self):
        raise NotImplementedError

    def evaluate(self):
        return {}


# --------------------------------------------------------------------------
# 1. Quadratic pair
# --------------------------------------------------------------------------
class QuadraticPair(Problem):
    """
    L_i(w) = s_i * || A_i (w - c_i) ||^2 / dim

    Hessian of L_i is H_i = 2 s_i A_i^T A_i / dim.
    """

    def __init__(self, A1, A2, c1, c2, s1=1.0, s2=1.0, w0=None, name="quadratic"):
        self.A = [A1.to(DTYPE), A2.to(DTYPE)]
        self.c = [c1.to(DTYPE), c2.to(DTYPE)]
        self.s = [float(s1), float(s2)]
        self.dim = A1.shape[1]
        w0 = torch.zeros(self.dim, dtype=DTYPE) if w0 is None else w0.to(DTYPE)
        self.w = nn.Parameter(w0.clone())
        self.name = name

    def shared_params(self):
        return [self.w]

    def losses(self):
        return [s * ((A @ (self.w - c)) ** 2).sum() / self.dim
                for A, c, s in zip(self.A, self.c, self.s)]

    def max_curvature(self) -> float:
        lam = 0.0
        for A, s in zip(self.A, self.s):
            H = 2 * s * A.T @ A / self.dim
            lam = max(lam, float(torch.linalg.eigvalsh(H).max()))
        return lam

    def evaluate(self):
        with torch.no_grad():
            return {"dist_to_c1": float((self.w - self.c[0]).norm()),
                    "dist_to_c2": float((self.w - self.c[1]).norm())}

    # ---- ready-made toys from the hand calculations ---------------------
    @staticmethod
    def symmetric_2d():
        """L1 = (x-1)^2 + y^2,  L2 = (x+1)^2 + y^2  (scaled by 1/2 because of /dim)."""
        I = torch.eye(2)
        return QuadraticPair(I, I, torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0]),
                             w0=torch.tensor([0.0, 2.0]), name="toy-symmetric")

    @staticmethod
    def imbalanced_2d(scale=10.0):
        """Same as symmetric but task 2 is `scale` times louder."""
        I = torch.eye(2)
        return QuadraticPair(I, I, torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0]),
                             s2=scale, w0=torch.tensor([0.0, 2.0]), name="toy-imbalanced")

    @staticmethod
    def aligned_2d():
        """
        Same minimum (origin) for both tasks, very different curvature directions.
        No true trade-off, but gradients conflict along the way.
        """
        A1 = torch.tensor([[3.0, 0.0], [0.0, 0.3]])
        R = torch.tensor([[math.cos(1.2), -math.sin(1.2)], [math.sin(1.2), math.cos(1.2)]])
        A2 = torch.tensor([[3.0, 0.0], [0.0, 0.3]]) @ R
        z = torch.zeros(2)
        return QuadraticPair(A1, A2, z, z, w0=torch.tensor([2.0, 2.0]), name="toy-aligned")

    @staticmethod
    def random(gen: torch.Generator, dim=10, aligned=None, max_log_imbalance=2.0,
               cond=10.0):
        """
        Random problem used to train the referee.
          aligned           : True/False/None(random) -> shared minimum or not
          max_log_imbalance : s2/s1 = exp(U[-m, m])
          cond              : condition number of each A_i
        """
        def rand_A():
            Q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=DTYPE))
            sv = torch.exp(torch.rand(dim, generator=gen, dtype=DTYPE) * math.log(cond))
            return Q @ torch.diag(sv) @ Q.T / sv.max() * 2

        if aligned is None:
            aligned = bool(torch.rand(1, generator=gen) < 0.5)
        c1 = torch.randn(dim, generator=gen, dtype=DTYPE)
        c2 = c1.clone() if aligned else torch.randn(dim, generator=gen, dtype=DTYPE)
        logr = (torch.rand(1, generator=gen, dtype=DTYPE) * 2 - 1) * max_log_imbalance
        w0 = c1 + 2 * torch.randn(dim, generator=gen, dtype=DTYPE)
        return QuadraticPair(rand_A(), rand_A(), c1, c2, s1=1.0, s2=float(torch.exp(logr)),
                             w0=w0, name="quad-aligned" if aligned else "quad-tradeoff")


# --------------------------------------------------------------------------
# 2. Multi-task regression with a shared trunk
# --------------------------------------------------------------------------
class MultiTaskRegression(Problem):
    """
    Synthetic data in the spirit of GradNorm's toy (Chen et al., 2018):
        u_i = rho * b + sqrt(1 - rho^2) * n_i     (task directions with cosine ~ rho)
        y_i = scale_i * tanh(u_i . x) + noise
    rho close to 1  -> related tasks; rho close to -1 -> opposing tasks.
    """

    def __init__(self, rho=0.0, scales=(1.0, 1.0), n_train=256, n_test=1024, in_dim=10,
                 hidden=32, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.name = f"mtr(rho={rho},scales={scales[0]:g}/{scales[1]:g})"
        b = torch.randn(in_dim, generator=g, dtype=DTYPE); b /= b.norm()
        us = []
        for _ in range(2):
            n = torch.randn(in_dim, generator=g, dtype=DTYPE)
            n -= (n @ b) * b; n /= n.norm()
            us.append(rho * b + math.sqrt(max(0.0, 1 - rho ** 2)) * n)

        def data(N):
            X = torch.randn(N, in_dim, generator=g, dtype=DTYPE)
            Y = [s * torch.tanh(2 * X @ u) + 0.05 * torch.randn(N, generator=g, dtype=DTYPE)
                 for u, s in zip(us, scales)]
            return X, Y

        self.X, self.Y = data(n_train)
        self.Xt, self.Yt = data(n_test)
        torch.manual_seed(seed)
        self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh()).to(DTYPE)
        self.heads = nn.ModuleList([nn.Linear(hidden, 1).to(DTYPE) for _ in range(2)])

    def shared_params(self):
        return list(self.trunk.parameters())

    def specific_params(self):
        return list(self.heads.parameters())

    def _losses(self, X, Y):
        h = self.trunk(X)
        return [((head(h).squeeze(-1) - y) ** 2).mean() for head, y in zip(self.heads, Y)]

    def losses(self):
        return self._losses(self.X, self.Y)

    def evaluate(self):
        with torch.no_grad():
            lt = self._losses(self.Xt, self.Yt)
        return {"test_loss_1": float(lt[0]), "test_loss_2": float(lt[1])}


# --------------------------------------------------------------------------
# 3. Physics-informed neural network
# --------------------------------------------------------------------------
class PoissonPINN(Problem):
    """
    Solve  u''(x) = -(k pi)^2 sin(k pi x)  on [0, 1],  u(0) = u(1) = 0.
    Exact solution: u(x) = sin(k pi x).
        L_physics  = mean (u'' - f)^2 over collocation points
        L_boundary = u(0)^2 + u(1)^2
    Larger k -> harder problem, stronger imbalance between the two losses.
    """

    def __init__(self, k=2, n_colloc=64, hidden=32, seed=0):
        self.name = f"pinn(k={k})"
        self.kf = k
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1)).to(DTYPE)
        self.x = torch.linspace(0, 1, n_colloc, dtype=DTYPE)[1:-1, None]
        self.xb = torch.tensor([[0.0], [1.0]], dtype=DTYPE)
        self.xe = torch.linspace(0, 1, 201, dtype=DTYPE)[:, None]

    def shared_params(self):
        return list(self.net.parameters())

    def f(self, x):
        return -(self.kf * math.pi) ** 2 * torch.sin(self.kf * math.pi * x)

    def losses(self):
        x = self.x.clone().requires_grad_(True)
        u = self.net(x)
        du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
        l_phys = ((d2u - self.f(x)) ** 2).mean()
        l_bc = (self.net(self.xb) ** 2).sum()
        return [l_phys, l_bc]

    def evaluate(self):
        with torch.no_grad():
            u = self.net(self.xe)
            ue = torch.sin(self.kf * math.pi * self.xe)
            rel = float((u - ue).norm() / ue.norm())
        return {"rel_l2_error": rel}
