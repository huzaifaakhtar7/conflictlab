"""
Quick demo (about 1 minute on CPU):  python demo.py

1. Hand example: cosine, conflict, PCGrad and MGDA on two gradient vectors
2. PINN: sum vs PCGrad vs MGDA vs clipped MGDA on u'' = f (shortened run)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conflictlab.aggregators import (ClippedMGDAAgg, MGDAAgg, PCGradAgg, SumAgg, cosine,  # noqa: E402
                                     pushes_uphill)
from conflictlab.problems import PoissonPINN  # noqa: E402
from conflictlab.trainer import train  # noqa: E402

torch.set_num_threads(2)

print("=" * 60)
print("1) Hand example:  g1 = (-2, 1),  g2 = (20, 10)")
print("=" * 60)
g1 = torch.tensor([-2.0, 1.0], dtype=torch.float64)
g2 = torch.tensor([20.0, 10.0], dtype=torch.float64)
G = torch.stack([g1, g2])
print(f"cos(g1, g2) = {cosine(g1, g2):+.3f}   -> {'CONFLICT' if cosine(g1, g2) < 0 else 'no conflict'}")
for agg in [SumAgg(), PCGradAgg(), MGDAAgg()]:
    d, _ = agg(G, {})
    dots = (G @ d).tolist()
    print(f"{agg.name:7s} d = ({d[0]:6.2f}, {d[1]:6.2f})   g1.d = {dots[0]:8.2f}   g2.d = {dots[1]:8.2f}"
          f"   {'-> some task goes UP' if pushes_uphill(G, d) else '-> both tasks go down'}")

print()
print("=" * 60)
print("2) PINN  u'' = -(2 pi)^2 sin(2 pi x),  u(0)=u(1)=0   (1500 steps)")
print("   L1 = physics loss, L2 = boundary loss")
print("=" * 60)
for agg in [SumAgg(), PCGradAgg(), MGDAAgg(), ClippedMGDAAgg(0.01)]:
    h = train(PoissonPINN(k=2, seed=0), agg, steps=1500, lr=1e-3, optimizer="adam", log_every=10)
    conflict = sum(c < 0 for c in h["cos"]) / len(h["cos"])
    print(f"{agg.name:16s} error vs exact = {h['eval']['rel_l2_error']:9.2e}   "
          f"L_physics = {h['final_loss'][0]:9.2e}   L_boundary = {h['final_loss'][1]:9.2e}   "
          f"conflict steps = {conflict:4.0%}")
print("\nMGDA sets the physics weight to ~0 and fails; clipping it at 1% fixes that.")
print("Full experiments:  python experiments/run_all.py   (see RESEARCH_GUIDE.md)")
