"""
Experiment 3 — physics-informed network for u'' = f on [0,1] with u(0) = u(1) = 0.

L1 = physics residual, L2 = boundary error. The exact solution sin(k pi x) makes BOTH zero, so
there is no true trade-off: any conflict here is a path conflict, which in principle can be
removed. k controls difficulty (and how much louder the physics loss is).

Outputs  results/exp3_pinn.csv, results/exp3_pinn.png
"""
import numpy as np

from common import RESULTS, color, plt, run_grid, table
from conflictlab.aggregators import ClippedMGDAAgg, MGDAAgg, NormalizedAgg, PCGradAgg, SumAgg, WeightedAgg
from conflictlab.problems import PoissonPINN

PROBLEMS = {f"pinn k={k}": (lambda s, k=k: PoissonPINN(k=k, seed=s)) for k in (1, 2, 4)}
AGGS = {
    "sum": lambda s: SumAgg(),
    "normalized": lambda s: NormalizedAgg(),
    "pcgrad": lambda s: PCGradAgg(s),
    "mgda": lambda s: MGDAAgg(),
    "weighted(0.25,0.75)": lambda s: WeightedAgg(beta=0.75),   # boundary weighted up
    # controls added after exp4 (see RESEARCH_GUIDE.md, finding 4)
    "mgda-clip(0.01)": lambda s: ClippedMGDAAgg(0.01),
    "weighted(0.01,0.99)": lambda s: WeightedAgg(beta=0.99),
}


def main(seeds=(0, 1), steps=3000):
    df, hists = run_grid(PROBLEMS, AGGS, seeds=list(seeds), tag="exp3_pinn",
                         train_kw=dict(steps=steps, lr=1e-3, optimizer="adam", log_every=10))
    print(table(df, ["rel_l2_error", "final_L1", "final_L2", "conflict_rate", "uphill_rate"])
          .to_string(index=False))

    probs, aggs = list(PROBLEMS), list(AGGS)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    width = 0.8 / len(aggs); x = np.arange(len(probs))
    for k, a in enumerate(aggs):
        sub = df[df.aggregator == a].groupby("problem")["rel_l2_error"]
        axes[0].bar(x + k * width, sub.mean().reindex(probs), width, color=color(a), label=a)
    axes[0].set_xticks(x + 0.4 - width / 2); axes[0].set_xticklabels(probs)
    axes[0].set_yscale("log"); axes[0].set_title("relative L2 error vs exact solution (lower = better)")
    axes[0].legend(fontsize=7)
    target = probs[-1]
    for a in aggs:
        h = hists[(target, a, 0)]
        steps_ = np.array(h["step"])
        cos = np.convolve(h["cos"], np.ones(10) / 10, mode="same")
        axes[1].plot(steps_, cos, color=color(a), lw=1.1, label=a)
        L = np.array(h["loss"])
        axes[2].semilogy(steps_, L[:, 0], color=color(a), lw=1.1)
        axes[2].semilogy(steps_, L[:, 1], color=color(a), lw=1.1, ls="--")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_title(f"{target}: cos(g_physics, g_boundary), smoothed"); axes[1].set_xlabel("step")
    axes[2].set_title(f"{target}: losses (solid physics, dashed boundary)"); axes[2].set_xlabel("step")
    fig.tight_layout(); fig.savefig(RESULTS / "exp3_pinn.png"); plt.close(fig)
    return df


if __name__ == "__main__":
    main()
