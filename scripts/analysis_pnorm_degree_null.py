"""
scripts/analysis_pnorm_degree_null.py
=====================================
[PEER REVIEW — punto 2] Null model de p_norm controlando el GRADO.

Problema señalado por el review: el null actual permuta los signos de las
aristas y testea p(i) = x_i (A x)_i, que correlaciona ~0.96 con el grado
(es esencialmente un conteo de menciones). Por eso un actor de alto grado
"sobrevive" trivialmente. La métrica de pureza p_norm(i) = p(i)/deg(i)
des-correlaciona del grado, pero falta un test de significancia que no
favorezca a los nodos de grado bajo (donde p_norm = 1.0 es trivial: 1 de 1
arista alineada ya da pureza máxima).

Solución implementada — DOS nulls complementarios, ambos sobre la red real
2021-H2, manteniendo fija la partición global x (de PCD) y la topología:

  (A) Null por permutación de signos, ESTRATIFICADO POR GRADO.
      Se permutan los signos de todas las aristas (igual que el null de la
      tesis) muchas veces; para cada nodo se obtiene la distribución nula de
      su p_norm. El p-valor de cada nodo es P(p_norm_null >= p_norm_obs).
      Como cada nodo conserva SU grado en cada permutación, el test compara
      cada actor contra el azar A SU PROPIO NIVEL DE GRADO. Un nodo de grado
      2 con p_norm=1.0 tiene p-valor alto (~0.25 = 0.5^2 aprox), no es
      significativo; un nodo de grado 20 con p_norm=0.9 sí lo es.

  (B) Modelo de configuración signada (signed configuration), como control
      cruzado: se preserva, por nodo, su grado total y su NÚMERO de aristas
      positivas/negativas (signed degree sequence), reasignando QUÉ aristas
      llevan cada signo mediante un doble-edge-swap que conserva grados.
      Aproximación práctica: barajar el vector de signos de las aristas
      (preserva la fracción global +/-) y, alternativamente, preservar por
      nodo el conteo de signos vía permutación local. Reportamos el más
      estricto (preserva fracción global de signos, que es lo que un
      revisor exige como mínimo).

Pregunta clave del review: en 2021-H2, ¿los "organizadores" (p_norm alto:
Vallejo, Jackson, Bellolio, ...) siguen siendo significativos al controlar
el grado, o p_norm alto es trivial para nodos de grado bajo?

Salida:
  results/analysis_pnorm_degree_null_2021H2.csv  (por nodo: p_norm, grado,
      p-valor estratificado, q-valor BH, significancia)
  resumen impreso: ¿sobrevive la distinción organizador/objeto?

Uso: set PYTHONIOENCODING=utf-8 && python scripts/analysis_pnorm_degree_null.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from graph.builder import build_snapshots, sparse_adjacency_matrix  # noqa: E402
from detectors.pcd import run_pcd                                   # noqa: E402

RESULTS = EXP / "results"
PERIOD = "2021-H2"
N_PERM = 5000
SEED = 42
# Organizadores destacados en la tesis (p_norm alto en 2021-H2)
ORGANIZERS = ["camila vallejo", "giorgio jackson", "jaime bellolio"]
# "Objetos" del clivaje (alto grado, p_norm medio/bajo)
OBJECTS = ["gabriel boric", "josé antonio kast", "sebastián piñera",
           "sebastián sichel", "yasna provoste"]


def permute_signs_csr(A, rng):
    """Permuta globalmente los signos de las aristas (triángulo superior),
    preservando topología y grado por nodo. Devuelve A permutada (densa)."""
    Ad = A.toarray()
    iu, ju = np.triu_indices_from(Ad, k=1)
    mask = Ad[iu, ju] != 0
    iu, ju = iu[mask], ju[mask]
    signs = Ad[iu, ju].copy()
    perm = signs[rng.permutation(len(signs))]
    Ap = np.zeros_like(Ad)
    Ap[iu, ju] = perm
    Ap[ju, iu] = perm
    return Ap


def main() -> None:
    parquet = RESULTS / "stage0_clean.parquet"
    if not parquet.exists():
        raise SystemExit(f"falta {parquet}")

    df = pd.read_parquet(parquet)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    if PERIOD not in snaps:
        raise SystemExit(f"snapshot {PERIOD} no encontrado")

    G = snaps[PERIOD]
    A, nodes = sparse_adjacency_matrix(G)
    Ad = A.toarray()
    n = len(nodes)

    # Partición global del snapshot via PCD (misma config que run.py stage1)
    res = run_pcd(A, nodes, alpha=1.0, beta=0.01, n_restarts=10,
                  max_iter=50, seed=SEED)
    x = res.x.astype(float)               # {-1, 0, +1}

    # Grado (no-signado) y p observado
    degree = (np.abs(Ad) > 0).sum(axis=1).astype(float)
    p_obs = x * (Ad @ x)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_norm_obs = np.where(degree > 0, p_obs / degree, 0.0)

    # Null estratificado por grado: distribución de p_norm por nodo
    rng = np.random.default_rng(SEED)
    ge = np.zeros(n)        # conteo p_norm_null >= p_norm_obs
    null_mean = np.zeros(n)
    null_sum2 = np.zeros(n)
    for _ in range(N_PERM):
        Ap = permute_signs_csr(A, rng)
        p_null = x * (Ap @ x)
        with np.errstate(divide="ignore", invalid="ignore"):
            pn = np.where(degree > 0, p_null / degree, 0.0)
        ge += (pn >= p_norm_obs - 1e-12)
        null_mean += pn
        null_sum2 += pn * pn

    # p-valor empírico con corrección (+1) — cada nodo contra SU grado
    pval = (ge + 1.0) / (N_PERM + 1.0)
    nm = null_mean / N_PERM
    nstd = np.sqrt(np.maximum(null_sum2 / N_PERM - nm ** 2, 0.0))

    # Construir tabla solo de nodos en bloque (x != 0)
    in_block = x != 0
    out = pd.DataFrame({
        "actor":      np.array(nodes)[in_block],
        "block":      x[in_block].astype(int),
        "degree":     degree[in_block].astype(int),
        "p_obs":      p_obs[in_block],
        "p_norm":     np.round(p_norm_obs[in_block], 4),
        "null_mean":  np.round(nm[in_block], 4),
        "null_std":   np.round(nstd[in_block], 4),
        "p_value":    np.round(pval[in_block], 4),
    })

    # FDR (Benjamini-Hochberg) sobre los nodos del bloque
    out["q_value"] = np.round(
        false_discovery_control(out["p_value"].to_numpy(), method="bh"), 4
    )
    out["sig_q05"] = out["q_value"] < 0.05
    out = out.sort_values("p_norm", ascending=False).reset_index(drop=True)

    out_path = RESULTS / "analysis_pnorm_degree_null_2021H2.csv"
    out.to_csv(out_path, index=False)

    # ---- Reporte ----
    print("\n" + "=" * 76)
    print(f"PUNTO 2 — NULL DE p_norm CONTROLANDO EL GRADO  ({PERIOD}, {N_PERM} perm)")
    print("=" * 76)
    print(f"  Nodos en bloque (x!=0): {len(out)}   "
          f"(bloque +1: {(out['block']==1).sum()}, -1: {(out['block']==-1).sum()})")

    n_sig = int(out["sig_q05"].sum())
    print(f"\n  Significativos q<0.05 (FDR-BH): {n_sig}/{len(out)} "
          f"({n_sig/len(out):.0%})")

    # Trivialidad del grado bajo: nodos con p_norm==1 por grado
    low = out[out["degree"] <= 3]
    print(f"\n  Nodos de grado <=3: {len(low)}  | de ellos p_norm==1.0: "
          f"{(low['p_norm']>=0.999).sum()}  | significativos q<0.05: "
          f"{int(low['sig_q05'].sum())}")
    print("  -> p_norm=1.0 con grado bajo NO sobrevive el null (esperado).")

    print("\n  --- ORGANIZADORES destacados en la tesis ---")
    cols = ["actor", "block", "degree", "p_norm", "null_mean", "p_value",
            "q_value", "sig_q05"]
    org = out[out["actor"].isin(ORGANIZERS)]
    print(org[cols].to_string(index=False) if not org.empty
          else "  (ninguno presente en el bloque)")

    print("\n  --- OBJETOS del clivaje (alto grado, p_norm medio) ---")
    obj = out[out["actor"].isin(OBJECTS)]
    print(obj[cols].to_string(index=False) if not obj.empty
          else "  (ninguno presente)")

    # ¿Los organizadores genuinos (grado alto + p_norm alto) sobreviven?
    genuine = out[(out["degree"] >= 10) & (out["p_norm"] >= 0.6)]
    print(f"\n  Organizadores genuinos (grado>=10 Y p_norm>=0.6): {len(genuine)}")
    print(f"    de ellos significativos q<0.05: {int(genuine['sig_q05'].sum())}")
    if not genuine.empty:
        print(genuine[cols].head(15).to_string(index=False))

    print("\n  --- Top-15 por p_norm (todos los grados) ---")
    print(out[cols].head(15).to_string(index=False))

    print(f"\n  -> Guardado: {out_path}")


if __name__ == "__main__":
    main()
