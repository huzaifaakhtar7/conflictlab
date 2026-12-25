"""
Experiment 2 — a real (small) neural network with a shared trunk and two heads.

Knobs:   rho    : how related the two tasks are (0.9 related, -0.9 opposed)
         scales : loss imbalance (1/1 balanced, 1/10 task 2 ten times louder)
Question: which aggregator gives the best balance, and does it depend on conflict/imbalance?

Outputs  results/exp2_multitask.csv, results/exp2_multitask.png
"""
import numpy as np

from common import RESULTS, color, plt, run_grid, table
from conflictlab.aggregators import MGDAAgg, NormalizedAgg, PCGradAgg, SumAgg, WeightedAgg
from conflictlab.problems import MultiTaskRegression

PROBLEMS = {}
for rho in (0.9, 0.0, -0.9):
    for sc in ((1.0, 1.0), (1.0, 10.0)):
        PROBLEMS[f"rho={rho:+.1f}, scale={sc[0]:g}/{sc[1]:g}"] = (
            lambda s, rho=rho, sc=sc: MultiTaskRegression(rho=rho, scales=sc, hidden=8, seed=s))

AGGS = {
    "sum": lambda s: SumAgg(),
    "normalized": lambda s: NormalizedAgg(),
    "pcgrad": lambda s: PCGradAgg(s),
    "mgda": lambda s: MGDAAgg(),
    "weighted(0.75,0.25)": lambda s: WeightedAgg(beta=0.25),
    "weighted(0.25,0.75)": lambda s: WeightedAgg(beta=0.75),
}


def main(seeds=(0, 1, 2), steps=800):
    df, hists = run_grid(PROBLEMS, AGGS, seeds=list(seeds), tag="exp2_multitask",
                         train_kw=dict(steps=steps, lr=3e-3, optimizer="adam", log_every=5))
    cols = ["log_improvement", "worst_ratio", "test_loss_1", "test_loss_2", "conflict_rate"]
    print(table(df, cols).to_string(index=False))

    probs = list(PROBLEMS); aggs = list(AGGS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    width = 0.8 / len(aggs); x = np.arange(len(probs))
    for k, a in enumerate(aggs):
        sub = df[df.aggregator == a].groupby("problem")
        m = sub["log_improvement"].mean().reindex(probs); s = sub["log_improvement"].std().reindex(probs)
        axes[0].bar(x + k * width, m, width, yerr=s, color=color(a), label=a)
        m = sub["worst_ratio"].mean().reindex(probs)
        axes[1].bar(x + k * width, m, width, color=color(a))
    for ax, t in zip(axes, ["mean log-improvement (higher = better)",
                            "worst task: L(T)/L(0) (lower = better)"]):
        ax.set_xticks(x + 0.4 - width / 2); ax.set_xticklabels(probs, rotation=25, ha="right")
        ax.set_title(t)
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(RESULTS / "exp2_multitask.png"); plt.close(fig)
    return df


if __name__ == "__main__":
    main()
