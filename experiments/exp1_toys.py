"""
Experiment 1 — see gradient conflict with your own eyes (2 weights, 3 toy problems).

  toy-symmetric  : L1 = ((x-1)^2 + y^2)/2,  L2 = ((x+1)^2 + y^2)/2      true trade-off
  toy-imbalanced : same but L2 is 10x louder                           trade-off + dominance
  toy-aligned    : both minima at the origin, different curvature        path conflict only

Outputs  results/exp1_toys.csv, results/exp1_trajectories.png, results/exp1_conflict.png
"""
import numpy as np
import torch

from common import RESULTS, color, plt, run_grid, table
from conflictlab.aggregators import MGDAAgg, NormalizedAgg, PCGradAgg, SumAgg, WeightedAgg
from conflictlab.problems import QuadraticPair

PROBLEMS = {
    "toy-symmetric": lambda s: QuadraticPair.symmetric_2d(),
    "toy-imbalanced": lambda s: QuadraticPair.imbalanced_2d(10.0),
    "toy-aligned": lambda s: QuadraticPair.aligned_2d(),
}
AGGS = {
    "sum": lambda s: SumAgg(),
    "normalized": lambda s: NormalizedAgg(),
    "pcgrad": lambda s: PCGradAgg(s),
    "mgda": lambda s: MGDAAgg(),
    "weighted(0.75,0.25)": lambda s: WeightedAgg(beta=0.25),
}


def main():
    df, hists = run_grid(PROBLEMS, AGGS, seeds=[0], tag="exp1_toys",
                         train_kw=dict(steps=300, lr=0.05, track_params=True))
    print(table(df, ["final_L1", "final_L2", "log_improvement", "conflict_rate", "uphill_rate"])
          .to_string(index=False))

    # ---- trajectories on contour plots ---------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    xs = np.linspace(-2.5, 2.5, 200); ys = np.linspace(-1.0, 3.0, 200)
    X, Y = np.meshgrid(xs, ys)
    for ax, (pname, pfn) in zip(axes, PROBLEMS.items()):
        prob = pfn(0)
        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                with torch.no_grad():
                    prob.w.copy_(torch.tensor([X[i, j], Y[i, j]]))
                    Z[i, j] = sum(float(L) for L in prob.losses())
        ax.contour(X, Y, np.log(Z + 1e-3), levels=25, cmap="Greys", linewidths=0.6)
        c1, c2 = prob.c[0].numpy(), prob.c[1].numpy()
        if np.allclose(c1, c2):
            ax.plot(*c1, "k*", ms=12, label="shared minimum")
        else:
            ax.plot([c1[0], c2[0]], [c1[1], c2[1]], "k-", lw=3, alpha=0.3, label="Pareto set")
            ax.plot(*c1, "k^", ms=8); ax.plot(*c2, "kv", ms=8)
        for aname in AGGS:
            P = np.array(hists[(pname, aname, 0)]["params"])
            ax.plot(P[:, 0], P[:, 1], "-", lw=1.6, color=color(aname), label=aname)
            ax.plot(P[-1, 0], P[-1, 1], "o", color=color(aname), ms=4)
        ax.plot(*P[0], "ks", ms=6)
        ax.set_title(pname); ax.set_xlim(-2.5, 2.5); ax.set_ylim(-1, 3); ax.set_aspect("equal")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Optimisation paths (square = start). Contours: log(L1 + L2)")
    fig.tight_layout(); fig.savefig(RESULTS / "exp1_trajectories.png"); plt.close(fig)

    # ---- cosine and losses over time --------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for col, pname in enumerate(PROBLEMS):
        for aname in AGGS:
            h = hists[(pname, aname, 0)]
            L = np.array(h["loss"])
            axes[0, col].plot(h["cos"], color=color(aname), lw=1.2, label=aname)
            axes[1, col].semilogy(L[:, 0], color=color(aname), lw=1.2)
            axes[1, col].semilogy(L[:, 1], color=color(aname), lw=1.2, ls="--")
        axes[0, col].axhline(0, color="k", lw=0.8)
        axes[0, col].set_title(pname); axes[0, col].set_ylabel("cos(g1, g2)")
        axes[1, col].set_ylabel("loss  (solid L1, dashed L2)"); axes[1, col].set_xlabel("step")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(RESULTS / "exp1_conflict.png"); plt.close(fig)


if __name__ == "__main__":
    main()
