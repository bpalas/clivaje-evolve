"""
scripts/core_normalized.py
=========================
Solucion al problema "p(i) ~ grado": normalizar por grado.

p(i)        = x_i (Ax)_i        -> escala con grado (volumen de menciones)
p_norm(i)   = p(i) / deg(i)     -> PUREZA DE ALINEACION en [-1, 1]
                                   fraccion neta de aristas consistentes con el clivaje

Interpretacion:
  p_norm = 1.0  -> todas las aristas del nodo respetan el clivaje (nucleo puro)
  p_norm = 0.0  -> mitad consistentes, mitad no (nodo ambiguo)
  p_norm < 0    -> el nodo contradice mas que respeta el clivaje

Test: corr(p_norm, grado) debe ser MUCHO menor que corr(p, grado).
Si p_norm reordena el ranking y sigue dando actores sensatos -> nucleo genuino.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.loader   import load_edges_csc
from graph.builder import build_snapshots, sparse_adjacency_matrix

EDGES   = r"D:/github/csc 2026/edgelists/edgelist_grande_full.csv"
RESULTS = ROOT / "results"


def main():
    df = load_edges_csc(EDGES, confianza={"alta", "media"}, drop_neutral=True)
    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    scores = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    scores = scores[~scores["actor"].astype(str).isin(["0", "nan", ""])]

    corr_rows = []
    detail_2021 = None

    for period, G in snaps.items():
        if G.number_of_nodes() < 20:
            continue
        A_s, nodes = sparse_adjacency_matrix(G)
        A_abs  = np.abs(A_s.toarray())
        degree = (A_abs > 0).sum(axis=1)

        sp = scores[scores["period"] == period].set_index("actor")
        p_obs  = np.array([sp.loc[n, "p_obs"] if n in sp.index else 0.0 for n in nodes])
        blocks = np.array([sp.loc[n, "block"] if n in sp.index else 0 for n in nodes])

        mask = (blocks != 0) & (degree > 0)
        if mask.sum() < 10:
            continue

        p_norm = np.zeros(len(nodes))
        p_norm[degree > 0] = p_obs[degree > 0] / degree[degree > 0]

        r_raw,  _ = pearsonr(p_obs[mask],  degree[mask])
        r_norm, _ = pearsonr(p_norm[mask], degree[mask])

        corr_rows.append({
            "period":          period,
            "corr_praw_deg":   round(r_raw, 3),
            "corr_pnorm_deg":  round(r_norm, 3),
        })

        if period == "2021-H2":
            d = pd.DataFrame({
                "actor":  np.array(nodes)[mask],
                "p_obs":  p_obs[mask],
                "degree": degree[mask],
                "p_norm": p_norm[mask],
                "block":  blocks[mask],
            })
            detail_2021 = d

    out = pd.DataFrame(corr_rows)
    print("\n=== CORRELACION CON GRADO: p(i) crudo vs p(i)/grado ===")
    print(out.to_string(index=False))
    print(f"\n  Media corr(p_raw, grado)  : {out['corr_praw_deg'].mean():.3f}")
    print(f"  Media corr(p_norm, grado) : {out['corr_pnorm_deg'].mean():.3f}")
    print(f"  Reduccion de dependencia  : "
          f"{out['corr_praw_deg'].mean() - out['corr_pnorm_deg'].mean():.3f}")

    if detail_2021 is not None:
        print("\n=== 2021-H2: TOP-15 por p(i) CRUDO (= grado) ===")
        top_raw = detail_2021.sort_values("p_obs", ascending=False).head(15)
        print(top_raw[["actor", "p_obs", "degree", "p_norm"]].to_string(index=False))

        print("\n=== 2021-H2: TOP-15 por p_norm (PUREZA, controla grado) ===")
        # Filtrar nodos con grado minimo para evitar ruido de bajo grado
        dmin = detail_2021[detail_2021["degree"] >= 5]
        top_norm = dmin.sort_values("p_norm", ascending=False).head(15)
        print(top_norm[["actor", "p_norm", "p_obs", "degree"]].to_string(index=False))

        detail_2021.to_csv(RESULTS / "core_normalized_2021H2.csv", index=False)
        print(f"\nGuardado: {RESULTS / 'core_normalized_2021H2.csv'}")

    out.to_csv(RESULTS / "core_normalized_corr.csv", index=False)


if __name__ == "__main__":
    main()
