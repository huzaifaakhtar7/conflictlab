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
# one fixed colour and line style per aggregator, used in every plot
COLORS = {"sum": "#0EA5E9", "normalized": "#F59E0B", "pcgrad": "#10B981", "mgda": "#4F46E5",
          "mgda-clip(0.01)": "#EC4899"}
STYLES = {"mgda-clip(0.01)": "--"}
INK, MUTED, GRID = "#0F172A", "#64748B", "#E2E8F0"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9, "text.color": INK, "font.size": 10,
})


def card(key, **kw):
    """Bordered container; the st-key-card* class gets a white background via CSS below."""
    return st.container(border=True, key=f"card_{key}", **kw)


def pretty(stem):
    """'exp4_rl_curve' -> 'Experiment 4 · RL curve'."""
    head, *rest = stem.split("_")
    words = " ".join({"rl": "RL", "ood": "OOD", "pinn": "PINN"}.get(w, w) for w in rest)
    words = words[:1].upper() + words[1:]
    return f"Experiment {head[3:]} · {words}" if head.startswith("exp") else stem.replace("_", " ")


st.set_page_config(page_title="ConflictLab", layout="wide")
st.html("""<style>
  [data-testid="stMainBlockContainer"] { padding-top: 2rem; padding-bottom: 2rem; }
  [class*="st-key-card_"] { background: #FFFFFF; }
</style>""")
st.title("ConflictLab", anchor=False)
st.caption("When task gradients point against each other (cos < 0), how should they be mixed? "
           "Compare sum, PCGrad, MGDA and more.")

tab1, tab2, tab3 = st.tabs(["Gradient playground", "Train live", "Saved results"])

# ---------------------------------------------------------------- 1. playground
with tab1:
    left, right = st.columns([1, 1.25], gap="medium")
    with left:
        with card("inputs"):
            st.markdown("**Task gradients**")
            c = st.columns(2)
            g1 = torch.tensor([c[0].number_input("g1 x", value=-2.0), c[1].number_input("g1 y", value=1.0)],
                              dtype=torch.float64)
            g2 = torch.tensor([c[0].number_input("g2 x", value=20.0), c[1].number_input("g2 y", value=10.0)],
                              dtype=torch.float64)
        G = torch.stack([g1, g2])
        cs = cosine(g1, g2)
        with card("cos"):
            st.metric("cos(g1, g2)", f"{cs:+.3f}")
            if cs < 0:
                st.badge("CONFLICT", color="red")
            else:
                st.badge("No conflict", color="green")
            st.caption("Task i decreases (first order) iff gᵢ·d > 0.")

    rows, dirs = [], {}
    for name, A in AGGS.items():
        d, _ = A()(G, {})
        dirs[name] = d
        dots = (G @ d).tolist()
        rows.append({"aggregator": name, "d": f"({d[0]:.2f}, {d[1]:.2f})", "g1·d": dots[0],
                     "g2·d": dots[1], "some task goes up?": "Yes" if pushes_uphill(G, d) else "No"})

    fig, ax = plt.subplots(figsize=(6, 5.2))
    vecs = [("g1", g1, INK, "-", 2.4, 5), ("g2", g2, "#94A3B8", "-", 2.4, 4)]
    vecs += [(n, d, COLORS[n], STYLES.get(n, "-"), 1.8, 3) for n, d in dirs.items()]
    for name, v, col, ls, lw, z in vecs:
        x, y = v.tolist()
        ax.plot([0, x], [0, y], color=col, ls=ls, lw=lw, label=name, zorder=z,
                solid_capstyle="round")
        if (x * x + y * y) > 0:  # head only: a tiny segment ending at the tip
            ax.annotate("", xy=(x, y), xytext=(x * 0.999, y * 0.999), zorder=z,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0, mutation_scale=14))
    pts = torch.cat([G, torch.stack(list(dirs.values())), torch.zeros(1, 2)])
    lo, hi = pts.min(0).values, pts.max(0).values
    pad = 0.08 * float((hi - lo).max()) + 1e-9
    ax.set_xlim(float(lo[0]) - pad, float(hi[0]) + pad)
    ax.set_ylim(float(lo[1]) - pad, float(hi[1]) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1); ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_title("Gradients and combined directions d")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    with right, card("plot"):
        st.pyplot(fig)
    plt.close(fig)

    with card("agg_table"):
        st.markdown("**Aggregators**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"g1·d": st.column_config.NumberColumn(format="%.3f"),
                                    "g2·d": st.column_config.NumberColumn(format="%.3f")})

# ---------------------------------------------------------------- 2. live training
with tab2:
    with card("controls"):
        c = st.columns([1.2, 2, 1.2])
        prob_name = c[0].selectbox("Problem", ["PINN (Poisson)", "Multi-task regression",
                                               "2-D toy: imbalanced", "2-D toy: aligned"])
        aggs = c[1].multiselect("Aggregators", list(AGGS), default=["sum", "pcgrad", "mgda", "mgda-clip(0.01)"])
        steps = c[2].slider("Steps", 100, 3000, 800, 100)
        kw = {}
        if prob_name.startswith("PINN"):
            k = st.slider("PINN frequency k", 1, 4, 2)
            make, kw = (lambda: PoissonPINN(k=k, seed=0)), dict(lr=1e-3, optimizer="adam")
        elif prob_name.startswith("Multi"):
            c = st.columns(2)
            rho = c[0].slider("Task relatedness rho", -1.0, 1.0, 0.0, 0.1)
            sc = c[1].slider("Task 2 scale", 1.0, 20.0, 1.0)
            make, kw = (lambda: MultiTaskRegression(rho=rho, scales=(1.0, sc))), dict(lr=1e-2, optimizer="adam")
        elif "imbalanced" in prob_name:
            make, kw = (lambda: QuadraticPair.imbalanced_2d(10.0)), dict(lr=0.02)
        else:
            make, kw = QuadraticPair.aligned_2d, dict(lr=0.05)
        run = st.button("Run", type="primary", disabled=not aggs)

    if run:
        hists, bar = {}, st.progress(0.0)
        for i, a in enumerate(aggs):
            with st.spinner(f"Training with {a}..."):
                hists[a] = train(make(), AGGS[a](), steps=steps, log_every=max(1, steps // 300), **kw)
            bar.progress((i + 1) / len(aggs))
        bar.empty()
        st.session_state["run"] = dict(hists=hists, problem=prob_name, steps=steps)

    res = st.session_state.get("run")
    if res is None:
        st.info("Pick a problem and some aggregators above, then press **Run** to train them "
                "side by side. Loss curves, cos(g1, g2) and a summary table will appear here.")
    else:
        hists = res["hists"]
        df = pd.DataFrame([{**summarize(h), "aggregator": a} for a, h in hists.items()])
        pinn = res["problem"].startswith("PINN") and "rel_l2_error" in df
        key, label = ("rel_l2_error", "lowest rel. L2 error") if pinn else \
                     ("log_improvement", "highest log-improvement")
        best = df.loc[df[key].idxmin() if pinn else df[key].idxmax()]
        with card("best"):
            c = st.columns([1, 1, 2])
            c[0].metric("Best method", best["aggregator"])
            c[1].metric(key, f"{best[key]:.3g}")
            c[2].caption(f"{res['problem']} · {res['steps']} steps · best = {label}")

        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        for a, h in hists.items():
            L = torch.tensor(h["loss"])
            style = dict(color=COLORS[a], ls=STYLES.get(a, "-"), lw=1.6, label=a)
            axs[0].semilogy(h["step"], L[:, 0], **style); axs[1].semilogy(h["step"], L[:, 1], **style)
            axs[2].plot(h["step"], h["cos"], alpha=.7, **{**style, "lw": 1.0})
        for ax, t in zip(axs, ["L1 (task 1 / physics)", "L2 (task 2 / boundary)", "cos(g1, g2)"]):
            ax.set_title(t); ax.set_xlabel("step")
        axs[2].axhline(0, color=MUTED, lw=0.6)
        axs[0].legend()
        fig.tight_layout()
        with card("curves"):
            st.pyplot(fig)
        plt.close(fig)

        num = df.select_dtypes("number").columns
        df[num] = df[num].map(lambda v: float(f"{v:.3g}"))
        with card("table"):
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3g") for c in num})

# ---------------------------------------------------------------- 3. saved results
with tab3:
    pngs = sorted(RESULTS.glob("*.png"))
    for i in range(0, len(pngs), 2):
        cols = st.columns(2, gap="medium")
        for col, png in zip(cols, pngs[i:i + 2]):
            with col, card(f"fig_{png.stem}"):
                st.markdown(f"**{pretty(png.stem)}**")
                st.image(str(png), width="stretch")
                st.caption(png.name)
    with card("csv"):
        st.markdown("**Result tables**")
        csv = st.selectbox("CSV", sorted(p.name for p in RESULTS.glob("*.csv")),
                           format_func=lambda n: f"{pretty(Path(n).stem)}  ({n})")
        if csv:
            st.dataframe(pd.read_csv(RESULTS / csv), hide_index=True, width="stretch")
