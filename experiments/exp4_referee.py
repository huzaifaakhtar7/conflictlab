"""
Experiment 4 — the learned referee.

  Phase 1  imitation : copy MGDA's alpha   ("training wheels")
  Phase 2  RL        : REINFORCE fine-tuning on random quadratic pairs (reward = mean
                       log-improvement, measured against MGDA on the same problem)
  Eval A   in-distribution  : 200 unseen random quadratic pairs (aligned vs trade-off)
  Eval B   out-of-distribution : the neural problems of exp2 and exp3, never seen in training
  Eval C   what did it learn? : alpha as a function of (cos, norm ratio), vs MGDA's formula

Outputs  results/referee_*.pt, results/exp4_*.csv, results/exp4_*.png
Run exp2 and exp3 first (their CSVs are reused as baselines for Eval B).
"""
import sys

import numpy as np
import pandas as pd
import torch

from common import RESULTS, color, plt, run_grid, table
from conflictlab.aggregators import MGDAAgg, NormalizedAgg, PCGradAgg, SumAgg
from conflictlab.problems import MultiTaskRegression, PoissonPINN, QuadraticPair
from conflictlab.referee import (Referee, RefereeAgg, conflict_features, load, min_norm_2,
                                 save, train_imitation, train_rl)


def train_referees(quick=False):
    torch.manual_seed(0)
    model = Referee()
    train_imitation(model, n_problems=100 if quick else 300, rounds=2, epochs=60 if quick else 150)
    save(model, RESULTS / "referee_imitation.pt")
    model, curve = train_rl(model, updates=60 if quick else 300)
    save(model, RESULTS / "referee_rl.pt")
    fig, ax = plt.subplots(figsize=(5, 3))
    c = np.array(curve); w = 10
    ax.plot(c, alpha=0.3, color="#DD8452")
    ax.plot(np.arange(w - 1, len(c)), np.convolve(c, np.ones(w) / w, mode="valid"), color="#DD8452")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("RL update"); ax.set_ylabel("reward advantage over MGDA")
    ax.set_title("Phase 2: RL fine-tuning")
    fig.tight_layout(); fig.savefig(RESULTS / "exp4_rl_curve.png"); plt.close(fig)


def referee_aggs():
    imi, rl = load(RESULTS / "referee_imitation.pt"), load(RESULTS / "referee_rl.pt")
    return {
        "referee(imitation)": lambda s: RefereeAgg(imi, safety=False, name="referee(imitation)"),
        "referee": lambda s: RefereeAgg(rl, safety=False, name="referee"),
        "referee+safety": lambda s: RefereeAgg(rl, safety=True, name="referee+safety"),
    }


def eval_in_distribution(n=200):
    gen = torch.Generator().manual_seed(999)              # unseen problems
    probs = [QuadraticPair.random(gen) for _ in range(n)]
    rows = []
    aggs = {"sum": lambda s: SumAgg(), "normalized": lambda s: NormalizedAgg(),
            "pcgrad": lambda s: PCGradAgg(s), "mgda": lambda s: MGDAAgg(), **referee_aggs()}
    from conflictlab.trainer import summarize, train
    for i, p0 in enumerate(probs):
        lr = 0.5 / p0.max_curvature()
        for a, afn in aggs.items():
            p = QuadraticPair(p0.A[0], p0.A[1], p0.c[0], p0.c[1], *p0.s, w0=p0.w.detach(),
                              name=p0.name)
            r = summarize(train(p, afn(i), steps=50, lr=lr))
            r.update({"aggregator": a, "problem": p0.name, "seed": i})
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(RESULTS / "exp4_in_distribution.csv", index=False)
    print("\nEval A: unseen random quadratic pairs (mean over problems)")
    print(df.groupby(["problem", "aggregator"])[["log_improvement", "worst_ratio", "uphill_rate"]]
          .mean().round(3).to_string())
    return df


def eval_out_of_distribution(quick=False):
    seeds_m, seeds_p = ([0], [0]) if quick else ([0, 1, 2], [0, 1])
    mtr = {f"rho={rho:+.1f}, scale={sc[0]:g}/{sc[1]:g}":
           (lambda s, rho=rho, sc=sc: MultiTaskRegression(rho=rho, scales=sc, hidden=8, seed=s))
           for rho in (0.0,) for sc in ((1.0, 1.0), (1.0, 10.0))}
    pinn = {f"pinn k={k}": (lambda s, k=k: PoissonPINN(k=k, seed=s)) for k in (2, 4)}
    dm, _ = run_grid(mtr, referee_aggs(), seeds_m, tag="exp4_ood_multitask",
                     train_kw=dict(steps=800, lr=3e-3, optimizer="adam", log_every=5))
    dp, _ = run_grid(pinn, referee_aggs(), seeds_p, tag="exp4_ood_pinn",
                     train_kw=dict(steps=3000, lr=1e-3, optimizer="adam", log_every=10))
    # merge with the baselines computed in exp2 / exp3
    try:
        bm = pd.read_csv(RESULTS / "exp2_multitask.csv"); bm = bm[bm.problem.isin(mtr)]
        bp = pd.read_csv(RESULTS / "exp3_pinn.csv"); bp = bp[bp.problem.isin(pinn)]
        bm = bm[bm.seed.isin(seeds_m)]; bp = bp[bp.seed.isin(seeds_p)]
        dm, dp = pd.concat([bm, dm]), pd.concat([bp, dp])
    except FileNotFoundError:
        print("(run exp2 and exp3 first to include baselines)")
    print("\nEval B1: multi-task network (never seen by the referee)")
    print(table(dm, ["log_improvement", "worst_ratio", "test_loss_1", "test_loss_2"]).to_string(index=False))
    print("\nEval B2: PINN (never seen by the referee)")
    print(table(dp, ["rel_l2_error", "final_L1", "final_L2"]).to_string(index=False))
    dm.to_csv(RESULTS / "exp4_ood_multitask_all.csv", index=False)
    dp.to_csv(RESULTS / "exp4_ood_pinn_all.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, d, metric, title in [(axes[0], dm, "log_improvement", "multi-task: log-improvement (higher better)"),
                                 (axes[1], dp, "rel_l2_error", "PINN: relative L2 error (lower better)")]:
        probs = sorted(d.problem.unique()); aggs = list(dict.fromkeys(d.aggregator))
        width = 0.8 / len(aggs); x = np.arange(len(probs))
        for k, a in enumerate(aggs):
            m = d[d.aggregator == a].groupby("problem")[metric].mean().reindex(probs)
            ax.bar(x + k * width, m, width, color=color(a), label=a)
        ax.set_xticks(x + 0.4 - width / 2); ax.set_xticklabels(probs, rotation=15)
        ax.set_title(title)
    axes[1].set_yscale("log"); axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(RESULTS / "exp4_out_of_distribution.png"); plt.close(fig)


def what_did_it_learn():
    imi, rl = load(RESULTS / "referee_imitation.pt"), load(RESULTS / "referee_rl.pt")
    cs = np.linspace(-1, 1, 81); lrs = np.linspace(-3, 3, 81)
    maps = {"MGDA (formula)": np.zeros((81, 81)), "referee (imitation)": np.zeros((81, 81)),
            "referee (after RL)": np.zeros((81, 81))}
    for i, lr_ in enumerate(lrs):
        for j, c in enumerate(cs):
            r = np.exp(lr_)
            g2 = torch.tensor([1.0, 0.0], dtype=torch.float64)
            g1 = r * torch.tensor([c, np.sqrt(max(0, 1 - c * c))], dtype=torch.float64)
            f = torch.tensor([c, lr_, 0.0, -0.05, 0.5], dtype=torch.float32)
            maps["MGDA (formula)"][i, j] = min_norm_2(g1, g2)
            maps["referee (imitation)"][i, j] = imi.alpha(f)
            maps["referee (after RL)"][i, j] = rl.alpha(f)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (t, M) in zip(axes, maps.items()):
        im = ax.imshow(M, origin="lower", extent=[-1, 1, -3, 3], aspect="auto", cmap="coolwarm",
                       vmin=0, vmax=1)
        ax.set_title(t); ax.set_xlabel("cos(g1, g2)"); ax.set_ylabel("log(|g1| / |g2|)")
    fig.colorbar(im, ax=axes, label="alpha (weight on task 1)")
    fig.savefig(RESULTS / "exp4_alpha_maps.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    if "--skip-train" not in sys.argv:
        train_referees(quick)
    what_did_it_learn()
    eval_in_distribution(50 if quick else 200)
    eval_out_of_distribution(quick)
