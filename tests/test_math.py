"""
Every number here was first worked out by hand in our discussion. If these pass, the code
does exactly the math we derived.   Run:  python -m pytest -q
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conflictlab.aggregators import (MGDAAgg, NormalizedAgg, PCGradAgg, SumAgg, cosine,  # noqa: E402
                                     is_common_descent, min_norm_2, min_norm_k)
from conflictlab.referee import Referee, conflict_features  # noqa: E402

T = lambda *x: torch.tensor(x, dtype=torch.float64)  # noqa: E731


def close(a, b, tol=1e-9):
    return torch.allclose(torch.as_tensor(a, dtype=torch.float64),
                          torch.as_tensor(b, dtype=torch.float64), atol=tol)


def test_cosine_examples():
    assert close(cosine(T(2, 4), T(1, 2)), 1.0)          # full agreement
    assert close(cosine(T(2, 0), T(0, 3)), 0.0)          # unrelated
    assert close(cosine(T(3, -1), T(-3, 1)), -1.0)       # full conflict
    assert close(cosine(T(-2, 1), T(2, 1)), -0.6)        # the (0, 0.5) example
    assert close(cosine(T(1.0), T(-1.0)), -1.0)          # 1 weight: signs only


def test_dominant_gradient_pushes_small_task_uphill():
    g1, g2 = T(-2, 1), T(20, 10)
    d = g1 + g2
    assert close(d, T(18, 11))
    assert close(g1 @ d, -25.0)                         # L1 goes UP
    assert not is_common_descent(torch.stack([g1, g2]), d)


def test_pcgrad_hand_numbers():
    G = torch.stack([T(-2, 1), T(20, 10)])
    d, _ = PCGradAgg()(G, {})
    assert close(d, T(7.2, 17.6))
    assert close(G[0] @ d, 3.2) and close(G[1] @ d, 320.0)
    assert is_common_descent(G, d)


def test_normalized_hand_numbers():
    G = torch.stack([T(-2, 1), T(20, 10)])
    d, _ = NormalizedAgg(rescale=False)(G, {})
    assert close(d, T(0, 2 / math.sqrt(5)), 1e-9)


def test_mgda_two_weights():
    G = torch.stack([T(-2, 1), T(2, 1)])
    assert close(min_norm_2(G[0], G[1]), 0.5)
    d, _ = MGDAAgg(scale_by_k=False)(G, {})
    assert close(d, T(0, 1))
    assert close(G[0] @ d, 1.0) and close(G[1] @ d, 1.0)


def test_mgda_pareto_point_one_weight():
    G = torch.stack([T(1.0), T(-1.0)])
    d, _ = MGDAAgg()(G, {})
    assert close(d, T(0.0))                              # nothing improves both -> stop


def test_mgda_k_tasks_matches_grid_search():
    torch.manual_seed(0)
    G = torch.randn(3, 5, dtype=torch.float64)
    lam = min_norm_k(G, iters=500)
    best = min(float(((a * G[0] + b * G[1] + (1 - a - b) * G[2]) ** 2).sum())
               for a in [i / 200 for i in range(201)] for b in [j / 200 for j in range(201)]
               if a + b <= 1 + 1e-12)
    assert float((lam @ G).pow(2).sum()) <= best + 1e-4


def test_mgda_alpha_is_function_of_cos_and_norm_ratio():
    """alpha_MGDA = (1 - r c) / (r^2 + 1 - 2 r c): the referee's first 2 features suffice."""
    torch.manual_seed(1)
    for _ in range(50):
        g1, g2 = torch.randn(7, dtype=torch.float64), torch.randn(7, dtype=torch.float64)
        r, c = float(g1.norm() / g2.norm()), cosine(g1, g2)
        a = min(1.0, max(0.0, (1 - r * c) / (r * r + 1 - 2 * r * c)))
        assert close(a, min_norm_2(g1, g2), 1e-9)


def test_tradeoff_lower_bound():
    """L1 + L2 = 2(w - 2.5)^2 + 0.5 >= 0.5 for L1=(w-2)^2, L2=(w-3)^2."""
    for w in torch.linspace(-5, 10, 301, dtype=torch.float64):
        assert float((w - 2) ** 2 + (w - 3) ** 2) >= 0.5 - 1e-12


def test_referee_shapes():
    f = conflict_features(T(1, 2), T(2, -1), T(1.0, 1.0), T(2.0, 2.0), 3, 10)
    assert f.shape == (5,)
    assert close(float(f[0]), 0.0, 1e-6)                # (1,2).(2,-1) = 0
    a = Referee().alpha(f)
    assert 0.0 < a < 1.0
    assert close(SumAgg()(torch.stack([T(1, 2), T(2, -1)]), {})[0], T(3, 1))
