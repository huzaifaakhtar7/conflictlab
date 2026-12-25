"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from conflictlab.trainer import summarize, train  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
torch.set_num_threads(2)

COLORS = {
    "sum": "#4C72B0", "normalized": "#55A868", "pcgrad": "#C44E52", "mgda": "#8172B2",
    "weighted(0.75,0.25)": "#CCB974", "weighted(0.25,0.75)": "#64B5CD",
    "referee": "#DD8452", "referee+safety": "#937860", "referee(imitation)": "#DA8BC3",
    "mgda-clip(0.01)": "#2CA02C", "weighted(0.01,0.99)": "#7F7F7F",
}

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def run_grid(problem_fns: dict, agg_fns: dict, seeds, train_kw: dict, tag: str, log=print):
    """
    problem_fns : {name: fn(seed) -> Problem}
    agg_fns     : {name: fn(seed) -> Aggregator}
    Returns (DataFrame of summaries, dict of full histories keyed by (problem, agg, seed)).
    """
    rows, hists = [], {}
    total = len(problem_fns) * len(agg_fns) * len(seeds)
    n, t0 = 0, time.time()
    for pname, pfn in problem_fns.items():
        for aname, afn in agg_fns.items():
            for s in seeds:
                h = train(pfn(s), afn(s), **train_kw)
                row = summarize(h)
                row.update({"problem": pname, "aggregator": aname, "seed": s})
                rows.append(row)
                hists[(pname, aname, s)] = h
                n += 1
                if n % max(1, total // 10) == 0 or n == total:
                    log(f"[{tag}] {n}/{total} runs  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{tag}.csv", index=False)
    return df, hists


def table(df: pd.DataFrame, cols, by=("problem", "aggregator")) -> pd.DataFrame:
    g = df.groupby(list(by))[cols]
    out = g.mean()
    if df["seed"].nunique() > 1:
        sd = g.std()
        for c in cols:
            out[c] = [f"{m:.3g} ± {s:.2g}" for m, s in zip(out[c], sd[c])]
    return out.reset_index()


def color(name):
    return COLORS.get(name, None)
