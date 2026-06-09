"""
scripts/validate_core.py
========================
VALIDACION CRITICA de H03: el nucleo polarizante NO es solo grado alto.

Test 1 — Correlacion p(i) vs grado:
  Si corr(p_i, degree) ~ 1, el nucleo = nodos mas mencionados (trivial).
  Si corr < 1 con varianza residual, p(i) captura algo que el grado no.

Test 2 — Divergencia de rankings:
  Cuantos nodos del top-K por p(i) NO estan en el top-K por grado.

Test 3 — Regresion residual:
  p(i) ~ grado. El residuo es la "polarizacion no explicada por exposicion".

Salida: results/validation_core.csv + diagnostico en consola.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.loader   import load_edges_csc
from graph.builder import build_snapshots, sparse_adjacency_matrix

EDGES   = r"D:/github/csc 2026/edgelists/edgelist_grande_full.csv"
RESULTS = ROOT / "results"


def main():
    print("Cargando corpus + snapshots...")
    df = load_edges_csc(EDGES, confianza={"alta", "media"}, drop_neutral=True)
    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)

    scores = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    scores = scores[~scores["actor"].astype(str).isin(["0", "nan", ""])]

    rows = []
    for period, G in snaps.items():
        if G.number_of_nodes() < 20:
            continue

        A_s, nodes = sparse_adjacency_matrix(G)
        idx = {n: i for i, n in enumerate(nodes)}

        # Grado total (nº de vecinos) y grado absoluto (suma |pesos|)
        A_abs = np.abs(A_s.toarray())
        degree     = (A_abs > 0).sum(axis=1)         # grado topológico
        weighted   = A_abs.sum(axis=1)               # grado ponderado

        sp = scores[scores["period"] == period].set_index("actor")
        p_obs = np.array([sp.loc[n, "p_obs"] if n in sp.index else 0.0
                          for n in nodes])

        # Solo nodos no-neutrales (los que tienen bloque)
        blocks = np.array([sp.loc[n, "block"] if n in sp.index else 0
                           for n in nodes])
        mask = blocks != 0
        if mask.sum() < 10:
            continue

        p_nn   = p_obs[mask]
        deg_nn = degree[mask]

        # Correlaciones
        r_pearson, _  = pearsonr(p_nn, deg_nn)
        r_spearman, _ = spearmanr(p_nn, deg_nn)

        # Divergencia top-20
        K = min(20, mask.sum())
        top_p   = set(np.array(nodes)[mask][np.argsort(p_nn)[::-1][:K]])
        top_deg = set(np.array(nodes)[np.argsort(degree)[::-1][:K]])
        divergence = 1 - len(top_p & top_deg) / K

        # R² de p ~ grado (cuánta varianza explica el grado)
        r2 = r_pearson ** 2

        rows.append({
            "period":        period,
            "n_nonneutral":  int(mask.sum()),
            "corr_pearson":  round(r_pearson, 3),
            "corr_spearman": round(r_spearman, 3),
            "r2_degree":     round(r2, 3),
            "var_residual":  round(1 - r2, 3),
            "top20_divergence": round(divergence, 3),
        })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "validation_core.csv", index=False)

    print("\n=== VALIDACION: p(i) vs GRADO ===")
    print(out.to_string(index=False))

    print("\n=== DIAGNOSTICO GLOBAL ===")
    print(f"  Correlacion Pearson media : {out['corr_pearson'].mean():.3f}")
    print(f"  Correlacion Spearman media: {out['corr_spearman'].mean():.3f}")
    print(f"  R2 medio (grado explica)  : {out['r2_degree'].mean():.3f}")
    print(f"  Varianza residual media   : {out['var_residual'].mean():.3f}")
    print(f"  Divergencia top-20 media  : {out['top20_divergence'].mean():.3f}")
    print()
    r2m = out["r2_degree"].mean()
    if r2m > 0.85:
        print("  [!] ALERTA: el grado explica >85% de p(i) -> nucleo ~ grado.")
    elif r2m > 0.5:
        print("  [OK] El grado explica parte, pero p(i) tiene varianza propia sustancial.")
    else:
        print("  [OK FUERTE] El grado explica <50% -> p(i) captura estructura genuina.")


if __name__ == "__main__":
    main()
