"""
scripts/core_plane.py
=====================
El nucleo polarizante vive en un PLANO bidimensional:
    eje X = grado (volumen / centralidad mediatica)
    eje Y = p_norm = pureza de alineacion con el clivaje

Esto resuelve el problema "p(i) ~ grado": ninguna dimension sola define el nucleo.
La taxonomia de 4 roles (H03) emerge de los cuadrantes:

    alto grado + alta pureza  -> NUCLEO ORGANIZADOR (lidera Y es consistente)
    alto grado + baja pureza  -> DISPUTADO (central pero con cruces de bloque)
    bajo grado + alta pureza  -> PERIFERIA LEAL (consistente pero marginal)
    bajo grado + baja pureza  -> NEUTRAL / RUIDO

Score compuesto del nucleo:
    core_score(i) = p_norm(i) * log(1 + degree(i))
    (premia simultaneamente pureza y volumen)
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.loader   import load_edges_csc
from graph.builder import build_snapshots, sparse_adjacency_matrix

EDGES   = r"D:/github/csc 2026/edgelists/edgelist_grande_full.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PERIOD  = "2021-H2"


def main():
    df = load_edges_csc(EDGES, confianza={"alta", "media"}, drop_neutral=True)
    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    scores = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    scores = scores[~scores["actor"].astype(str).isin(["0", "nan", ""])]

    G = snaps[PERIOD]
    A_s, nodes = sparse_adjacency_matrix(G)
    A_abs  = np.abs(A_s.toarray())
    degree = (A_abs > 0).sum(axis=1)

    sp = scores[scores["period"] == PERIOD].set_index("actor")
    p_obs  = np.array([sp.loc[n, "p_obs"] if n in sp.index else 0.0 for n in nodes])
    blocks = np.array([sp.loc[n, "block"] if n in sp.index else 0 for n in nodes])

    mask = (blocks != 0) & (degree >= 5)   # grado minimo para evitar ruido
    p_norm = np.where(degree > 0, p_obs / np.maximum(degree, 1), 0.0)

    d = pd.DataFrame({
        "actor":  np.array(nodes)[mask],
        "degree": degree[mask],
        "p_norm": p_norm[mask],
        "p_obs":  p_obs[mask],
        "block":  blocks[mask],
    })
    d["core_score"] = d["p_norm"] * np.log1p(d["degree"])

    # Umbrales por mediana
    deg_med  = d["degree"].median()
    pur_med  = d["p_norm"].median()

    def role(r):
        hi_deg = r["degree"] >= deg_med
        hi_pur = r["p_norm"] >= pur_med
        if hi_deg and hi_pur:   return "nucleo_organizador"
        if hi_deg and not hi_pur: return "disputado"
        if not hi_deg and hi_pur: return "periferia_leal"
        return "marginal"

    d["rol_plano"] = d.apply(role, axis=1)

    print(f"=== {PERIOD}: TOP-15 por CORE_SCORE (pureza x log-grado) ===")
    top = d.sort_values("core_score", ascending=False).head(15)
    print(top[["actor", "core_score", "degree", "p_norm", "block"]].to_string(index=False))

    print(f"\n=== DISTRIBUCION DE ROLES (plano grado x pureza) ===")
    print(d["rol_plano"].value_counts().to_string())

    # --- Figura: scatter del plano ---
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = {"nucleo_organizador": "#c0392b", "disputado": "#e67e22",
              "periferia_leal": "#2980b9", "marginal": "#95a5a6"}
    for rol, c in colors.items():
        sub = d[d["rol_plano"] == rol]
        ax.scatter(sub["degree"], sub["p_norm"], c=c, label=rol.replace("_", " "),
                   alpha=0.7, s=40, edgecolors="white", linewidth=0.5)

    ax.axvline(deg_med, color="gray", linestyle=":", alpha=0.6)
    ax.axhline(pur_med, color="gray", linestyle=":", alpha=0.6)

    # Etiquetado curado: actores reconocibles, offsets dirigidos por rol
    # para evitar superposicion. Disputados -> etiqueta a la derecha;
    # organizadores -> etiqueta arriba-izquierda.
    disputados   = ["gabriel boric", "sebastián piñera", "yasna provoste",
                    "josé antonio kast", "sebastián sichel"]
    organizadores = ["camila vallejo", "giorgio jackson", "jaime bellolio",
                     "jaime naranjo", "karol cariola", "michelle bachelet"]
    idx = {r["actor"]: r for _, r in d.iterrows()}

    for name in disputados:
        if name in idx:
            r = idx[name]
            ax.annotate(name.title(), (r["degree"], r["p_norm"]),
                        fontsize=8, alpha=0.9, fontweight="bold",
                        xytext=(8, 0), textcoords="offset points",
                        ha="left", va="center")
    for k, name in enumerate(organizadores):
        if name in idx:
            r = idx[name]
            dy = 10 + (k % 3) * 6   # escalonar verticalmente para no chocar
            ax.annotate(name.title(), (r["degree"], r["p_norm"]),
                        fontsize=8, alpha=0.9,
                        xytext=(-5, dy), textcoords="offset points",
                        ha="right", va="bottom",
                        arrowprops=dict(arrowstyle="-", color="gray",
                                        alpha=0.4, lw=0.5))

    ax.set_xlabel("Grado (centralidad mediática / volumen)")
    ax.set_ylabel("Pureza de alineación  p(i)/grado(i)")
    ax.set_title(f"Plano del núcleo polarizante — {PERIOD}\n"
                 "El núcleo organizador requiere volumen ALTO y pureza ALTA")
    ax.set_xscale("log")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.savefig(FIGURES / "fig5_core_plane.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nOK fig5_core_plane.png")

    d.to_csv(RESULTS / "core_plane_2021H2.csv", index=False)
    print(f"Guardado: core_plane_2021H2.csv")


if __name__ == "__main__":
    main()
