"""
scripts/make_figures.py
=======================
Genera las 4 figuras principales de la tesis a partir de los resultados
de las Stages 1-4. Salida en experiments/figures/ (PNG 300 dpi para LaTeX).

Uso:
    python scripts/make_figures.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT    = Path(__file__).parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

ESTALLIDO = "2019-H2"


def _period_index(periods):
    """Convierte etiquetas '2014-H1' en posiciones x ordenadas."""
    return list(range(len(periods)))


# ============================================================ #
# FIG 1 — Polarización temporal (POL + CC_neg)
# ============================================================ #

def fig1_pol_temporal():
    df = pd.read_csv(RESULTS / "stage1_detection" / "H01_benchmark.csv")
    df = df.sort_values("period").reset_index(drop=True)
    x = _period_index(df["period"])

    fig, ax1 = plt.subplots(figsize=(11, 5))

    color1 = "#c0392b"
    ax1.plot(x, df["pcd_POL"], "o-", color=color1, linewidth=2,
             markersize=5, label="POL (polarización)")
    ax1.set_xlabel("Periodo semestral")
    ax1.set_ylabel("POL = xᵀAx / |S|", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "#2980b9"
    ax2.plot(x, df["pcd_CC_neg"], "s--", color=color2, linewidth=1.5,
             markersize=4, alpha=0.7, label="CC⁻ (antagonismo inter-bloque)")
    ax2.set_ylabel("CC⁻", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(0, 1.05)
    ax2.grid(False)

    # Marcar estallido
    if ESTALLIDO in df["period"].values:
        idx = df[df["period"] == ESTALLIDO].index[0]
        ax1.axvline(idx, color="gray", linestyle=":", linewidth=1.5)
        ax1.annotate("Estallido\noct 2019", xy=(idx, df["pcd_POL"].max()*0.95),
                     xytext=(idx+1, df["pcd_POL"].max()*0.95),
                     fontsize=9, color="gray")

    ax1.set_xticks(x)
    ax1.set_xticklabels(df["period"], rotation=90, fontsize=7)
    ax1.set_title("Polarización estructural de la élite chilena (2014–2026)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    fig.savefig(FIGURES / "fig1_pol_temporal.png")
    plt.close(fig)
    print("OK fig1_pol_temporal.png")


# ============================================================ #
# FIG 2 — Persistencia del núcleo polarizante
# ============================================================ #

def fig2_nucleo_persistencia():
    df = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    df = df[~df["actor"].astype(str).isin(["0", "nan", ""])]
    nucleo = df[df["role"] == "nucleo_polarizante"].copy()

    # Actores que aparecen en >= 8 periodos
    counts = nucleo.groupby("actor")["period"].nunique().sort_values(ascending=False)
    top_actors = counts[counts >= 8].index.tolist()

    periods = sorted(df["period"].unique())
    pidx = {p: i for i, p in enumerate(periods)}

    # Matriz actor × periodo (1 si en núcleo)
    M = np.zeros((len(top_actors), len(periods)))
    pobs = {}
    for _, row in nucleo.iterrows():
        if row["actor"] in top_actors:
            M[top_actors.index(row["actor"]), pidx[row["period"]]] = 1
            pobs[row["actor"]] = pobs.get(row["actor"], 0) + row["p_obs"]

    # Ordenar actores por nº de periodos
    order = np.argsort(M.sum(axis=1))[::-1]
    M = M[order]
    actors_sorted = [top_actors[i] for i in order]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(M, aspect="auto", cmap="Reds", interpolation="nearest")

    ax.set_xticks(range(len(periods)))
    ax.set_xticklabels(periods, rotation=90, fontsize=7)
    ax.set_yticks(range(len(actors_sorted)))
    ax.set_yticklabels([a.title() for a in actors_sorted], fontsize=8)
    ax.set_title("Persistencia del núcleo polarizante (actores en ≥ 8 de 25 periodos)")
    ax.set_xlabel("Periodo semestral")

    # Línea estallido
    if ESTALLIDO in pidx:
        ax.axvline(pidx[ESTALLIDO], color="#2980b9", linestyle=":", linewidth=2)

    fig.savefig(FIGURES / "fig2_nucleo_persistencia.png")
    plt.close(fig)
    print(f"OK fig2_nucleo_persistencia.png ({len(actors_sorted)} actores)")


# ============================================================ #
# FIG 3 — Align_T por macro-tema
# ============================================================ #

def fig3_align_t():
    df = pd.read_csv(RESULTS / "stage3_H02b_align_t_v2.csv")
    df = df.sort_values("align_T", ascending=True).reset_index(drop=True)

    null_mean = df["null_mean"].iloc[0]
    null_std  = df["null_std"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 7))
    y = range(len(df))
    colors = ["#27ae60" if v > null_mean + 2*null_std else "#95a5a6"
              for v in df["align_T"]]
    ax.barh(y, df["align_T"], color=colors, alpha=0.85)

    # Línea del null model
    ax.axvline(null_mean, color="#c0392b", linestyle="--", linewidth=2,
               label=f"Null model (μ={null_mean:.3f})")
    ax.axvspan(null_mean - 2*null_std, null_mean + 2*null_std,
               alpha=0.15, color="#c0392b", label="± 2σ null")

    ax.set_yticks(y)
    ax.set_yticklabels([t.replace("_", " ").title() for t in df["macro_topic"]],
                       fontsize=9)
    ax.set_xlabel("Align_T (alineación con el eje de clivaje global)")
    ax.set_title("Align_T por macro-tema — el clivaje organiza temas no-políticos\n"
                 "(sin prefiltrado del corpus)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1)

    fig.savefig(FIGURES / "fig3_align_t.png")
    plt.close(fig)
    print("OK fig3_align_t.png")


# ============================================================ #
# FIG 4 — Estabilidad temporal (eigenvector L^±)
# ============================================================ #

def fig4_estabilidad():
    df = pd.read_csv(RESULTS / "stage4_H04_stability.csv")
    df = df.dropna(subset=["eigvec_corr"]).sort_values("period").reset_index(drop=True)
    x = _period_index(df["period"])

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(x, df["eigvec_corr"], "o-", color="#8e44ad", linewidth=2, markersize=5)
    ax.axhline(df["eigvec_corr"].mean(), color="gray", linestyle="--",
               linewidth=1, label=f"Media r = {df['eigvec_corr'].mean():.3f}")

    # Marcar mínimo
    imin = df["eigvec_corr"].idxmin()
    ax.annotate(f"mínimo (r={df['eigvec_corr'].min():.2f})\nelección Piñera",
                xy=(imin, df["eigvec_corr"].min()),
                xytext=(imin+1.5, df["eigvec_corr"].min()-0.05),
                fontsize=9, color="#c0392b",
                arrowprops=dict(arrowstyle="->", color="#c0392b"))

    # Marcar estallido
    transitions = [f"{p}" for p in df["period"]]
    if ESTALLIDO in df["period"].values:
        idx = df[df["period"] == ESTALLIDO].index[0]
        ax.axvline(idx, color="#2980b9", linestyle=":", linewidth=2)
        ax.annotate("Estallido\n(r alto = estable)", xy=(idx, df["eigvec_corr"].iloc[idx]),
                    xytext=(idx-3, 0.9), fontsize=9, color="#2980b9")

    ax.set_xticks(x)
    ax.set_xticklabels(df["period"], rotation=90, fontsize=7)
    ax.set_ylabel("Correlación eigenvector L^± entre t y t+1")
    ax.set_xlabel("Transición semestral")
    ax.set_title("Estabilidad estructural del clivaje (2014–2026)\n"
                 "El estallido NO rompió el eje — el mínimo es la transición electoral 2016–2017")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=9)

    fig.savefig(FIGURES / "fig4_estabilidad.png")
    plt.close(fig)
    print("OK fig4_estabilidad.png")


if __name__ == "__main__":
    print("Generando figuras...")
    fig1_pol_temporal()
    fig2_nucleo_persistencia()
    fig3_align_t()
    fig4_estabilidad()
    print(f"\nFiguras guardadas en: {FIGURES}")
