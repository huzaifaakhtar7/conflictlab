"""ConflictLab Streamlit app.   Run:  streamlit run streamlit_app.py"""
import sys
from pathlib import Path

import torch  # must load before pandas: on Windows, pandas first breaks torch's c10.dll init

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from conflictlab.aggregators import (ClippedMGDAAgg, MGDAAgg, NormalizedAgg,  # noqa: E402
                                     PCGradAgg, SumAgg, cosine, pushes_uphill)
from conflictlab.problems import MultiTaskRegression, PoissonPINN, QuadraticPair  # noqa: E402
from conflictlab.trainer import summarize, train  # noqa: E402

torch.set_num_threads(2)
RESULTS = ROOT / "results"
AGGS = {"sum": SumAgg, "normalized": NormalizedAgg, "pcgrad": PCGradAgg, "mgda": MGDAAgg,
        "mgda-clip(0.01)": lambda: ClippedMGDAAgg(0.01)}

st.set_page_config(page_title="ConflictLab", layout="wide")
st.title("ConflictLab: resolving gradient conflicts")
st.caption("Multi-objective training: when task gradients point against each other (cos < 0), "
           "how should they be mixed? Compare sum, PCGrad, MGDA and more.")

tab1, tab2, tab3 = st.tabs(["Gradient playground", "Train live", "Saved results"])

# ---------------------------------------------------------------- 1. playground
with tab1:
    c = st.columns(4)
    g1 = torch.tensor([c[0].number_input("g1 x", value=-2.0), c[1].number_input("g1 y", value=1.0)],
                      dtype=torch.float64)
    g2 = torch.tensor([c[2].number_input("g2 x", value=20.0), c[3].number_input("g2 y", value=10.0)],
                      dtype=torch.float64)
    G = torch.stack([g1, g2])
    cs = cosine(g1, g2)
    st.metric("cos(g1, g2)", f"{cs:+.3f}", "CONFLICT" if cs < 0 else "no conflict",
              delta_color="inverse" if cs < 0 else "normal")
    rows, fig, ax = [], *plt.subplots(figsize=(5, 5))
    for v, name, col in [(g1, "g1", "k"), (g2, "g2", "gray")]:
        ax.annotate("", xy=v.tolist(), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax.text(*v.tolist(), name)
    for (name, A), col in zip(AGGS.items(), ["C0", "C1", "C2", "C3", "C4"]):
        d, _ = A()(G, {})
        dots = (G @ d).tolist()
        rows.append({"aggregator": name, "d": f"({d[0]:.2f}, {d[1]:.2f})", "g1·d": dots[0],
                     "g2·d": dots[1], "some task goes up?": pushes_uphill(G, d)})
        ax.annotate("", xy=d.tolist(), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, alpha=.7))
        ax.text(*d.tolist(), name, color=col, fontsize=8)
    pts = torch.cat([G, torch.zeros(1, 2)])
    m = float(pts.abs().max()) * 1.3 + 1e-9
    ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.axhline(0, lw=.5); ax.axvline(0, lw=.5)
    ax.set_aspect("equal")
    l, r = st.columns([1, 1])
    l.dataframe(pd.DataFrame(rows), hide_index=True)
    l.caption("Task i decreases (first order) iff gᵢ·d > 0.")
    r.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------- 2. live training
with tab2:
    c = st.columns(3)
    prob_name = c[0].selectbox("Problem", ["PINN (Poisson)", "Multi-task regression",
                                           "2-D toy: imbalanced", "2-D toy: aligned"])
    aggs = c[1].multiselect("Aggregators", list(AGGS), default=["sum", "pcgrad", "mgda", "mgda-clip(0.01)"])
    steps = c[2].slider("Steps", 100, 3000, 800, 100)
    kw = {}
    if prob_name.startswith("PINN"):
        k = st.slider("PINN frequency k", 1, 4, 2)
        make, kw = (lambda: PoissonPINN(k=k, seed=0)), dict(lr=1e-3, optimizer="adam")
    elif prob_name.startswith("Multi"):
        rho = st.slider("Task relatedness rho", -1.0, 1.0, 0.0, 0.1)
        sc = st.slider("Task 2 scale", 1.0, 20.0, 1.0)
        make, kw = (lambda: MultiTaskRegression(rho=rho, scales=(1.0, sc))), dict(lr=1e-2, optimizer="adam")
    elif "imbalanced" in prob_name:
        make, kw = (lambda: QuadraticPair.imbalanced_2d(10.0)), dict(lr=0.02)
    else:
        make, kw = QuadraticPair.aligned_2d, dict(lr=0.05)

    if st.button("Run", type="primary") and aggs:
        hists, bar = {}, st.progress(0.0)
        for i, a in enumerate(aggs):
            with st.spinner(f"Training with {a}..."):
                hists[a] = train(make(), AGGS[a](), steps=steps, log_every=max(1, steps // 300), **kw)
            bar.progress((i + 1) / len(aggs))
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        for a, h in hists.items():
            L = torch.tensor(h["loss"])
            axs[0].semilogy(h["step"], L[:, 0], label=a); axs[1].semilogy(h["step"], L[:, 1], label=a)
            axs[2].plot(h["step"], h["cos"], label=a, alpha=.6)
        for ax, t in zip(axs, ["L1 (task 1 / physics)", "L2 (task 2 / boundary)", "cos(g1, g2)"]):
            ax.set_title(t); ax.set_xlabel("step")
        axs[0].legend()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(pd.DataFrame([summarize(h) for h in hists.values()]), hide_index=True)

# ---------------------------------------------------------------- 3. saved results
with tab3:
    for png in sorted(RESULTS.glob("*.png")):
        with st.expander(png.stem, expanded=False):
            st.image(str(png))
    csv = st.selectbox("CSV", sorted(p.name for p in RESULTS.glob("*.csv")))
    if csv:
        st.dataframe(pd.read_csv(RESULTS / csv), hide_index=True)
