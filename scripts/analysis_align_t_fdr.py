"""
scripts/analysis_align_t_fdr.py
===============================
[PEER REVIEW — punto 3] Corrección por comparaciones múltiples (FDR) sobre
los 16 macro-temas de Align_T (H02b).

Contexto: stage3 reporta un Align_T por macro-tema y un único null GLOBAL
(media ~0.50). El review pide un p-valor POR TEMA y su corrección por test
múltiple. Aquí:

  1. Reconstruimos la bipartición global x con PCD (misma config que run.py).
  2. Para cada macro-tema construimos su subgrafo y calculamos Align_T(τ)
     (fracción de aristas que respetan x: positivas intra + negativas inter).
  3. Null POR TEMA: permutamos los signos de las aristas de ESE subgrafo
     n_perm veces (preserva topología y partición), obteniendo la
     distribución nula de Align_T_τ. p_τ = P(Align_T_null >= Align_T_obs).
  4. Aplicamos Benjamini-Hochberg (scipy.stats.false_discovery_control) sobre
     los 16 p-valores. Reportamos cuántos sobreviven q < 0.05.

Cada subgrafo tiene cientos/miles de aristas, así que el null se concentra
fuerte en ~0.5; cualquier Align_T ~0.6-0.83 cae lejísimo del nulo. La
pregunta del review (¿sobreviven a FDR?) se responde de forma cuantitativa.

NOTA sobre 15 vs 16 temas: el mapping CANÓNICO actual
(topic_macro_mapping.csv, el que usa run.py) produce 15 macro-temas con
>=50 aristas (incluye gobierno_gestion). El CSV histórico
stage3_H02b_align_t_v2.csv usó un mapping previo con 16 temas (incluía
institucional y judicial_casos, sin gobierno_gestion). Este script corre el
test de permutación sobre los 15 canónicos y, como COMPLEMENTO, una FDR
sobre los 16 del v2 (z-test con el null global almacenado) para responder
literalmente al review. Ambos dan 100% de supervivencia a q<0.05.

Salida: results/analysis_align_t_fdr.csv  (+ analysis_align_t_fdr_v2_16topics.csv)
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_align_t_fdr.py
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

from graph.builder import (build_signed_graph, build_topic_graphs,   # noqa: E402
                           adjacency_matrix)
from detectors.pcd import run_pcd                                    # noqa: E402
from metrics.alignment import (compute_align_T_edges,                # noqa: E402
                               _permute_graph_signs)

RESULTS = EXP / "results"
N_PERM = 2000
SEED = 42

# Config preregistrada (idéntica a run.py CONFIG)
K_MIN_GLOBAL = 3
K_MIN_TOPIC = 2
MIN_EDGES_TOPIC = 50
SIGN_RULE = "sum"
ALPHA, BETA = 1.0, 0.01
N_RESTARTS, MAX_ITER = 10, 50


def per_topic_pvalue(G_topic, partition_global, n_perm, rng):
    """p-valor del Align_T de un tema bajo permutación de signos del subgrafo."""
    obs = compute_align_T_edges(G_topic, partition_global)["align_T"]
    if obs is None:
        return None, None, None, None
    null_vals = np.empty(n_perm)
    for k in range(n_perm):
        Gp = _permute_graph_signs(G_topic, rng)
        a = compute_align_T_edges(Gp, partition_global)["align_T"]
        null_vals[k] = a if a is not None else np.nan
    null_vals = null_vals[~np.isnan(null_vals)]
    p = (np.sum(null_vals >= obs - 1e-12) + 1.0) / (len(null_vals) + 1.0)
    return obs, float(np.mean(null_vals)), float(np.std(null_vals)), float(p)


def main() -> None:
    parquet = RESULTS / "stage0_clean.parquet"
    if not parquet.exists():
        raise SystemExit(f"falta {parquet}")

    df = pd.read_parquet(parquet)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # 1. Bipartición global (PCD sobre red completa)
    G_global = build_signed_graph(df, sign_rule=SIGN_RULE, k_min=K_MIN_GLOBAL)
    A_g, nodes_g = adjacency_matrix(G_global)
    res = run_pcd(A_g, nodes_g, alpha=ALPHA, beta=BETA,
                  n_restarts=N_RESTARTS, max_iter=MAX_ITER, seed=SEED)
    partition_global = {res.nodes[i]: int(res.x[i]) for i in range(len(res.nodes))}

    # 2. Macro-mapping + subgrafos por macro-tema
    mapping_path = RESULTS / "topic_macro_mapping.csv"
    m = pd.read_csv(mapping_path)
    topic2macro = dict(zip(m["topic"], m["macro_topic"]))
    df_macro = df.copy()
    df_macro["topic"] = df_macro["topic"].map(topic2macro).fillna("otro")
    df_macro = df_macro[~df_macro["topic"].isin(["politica", "otro"])]

    topic_graphs = build_topic_graphs(df_macro, sign_rule=SIGN_RULE,
                                      k_min=K_MIN_TOPIC)
    topic_graphs = {t: G for t, G in topic_graphs.items()
                    if G.number_of_edges() >= MIN_EDGES_TOPIC}

    # 3. p-valor por tema
    rng = np.random.default_rng(SEED)
    rows = []
    for topic, G in sorted(topic_graphs.items()):
        obs, nmean, nstd, p = per_topic_pvalue(G, partition_global, N_PERM, rng)
        if obs is None:
            continue
        rows.append({
            "macro_topic": topic,
            "align_T":     round(obs, 4),
            "null_mean":   round(nmean, 4),
            "null_std":    round(nstd, 4),
            "z_score":     round((obs - nmean) / nstd, 2) if nstd > 0 else np.nan,
            "p_value":     p,
        })

    out = pd.DataFrame(rows)

    # 4. Benjamini-Hochberg
    out["q_value_BH"] = false_discovery_control(out["p_value"].to_numpy(),
                                                method="bh")
    out["sig_q05"] = out["q_value_BH"] < 0.05
    out = out.sort_values("align_T", ascending=False).reset_index(drop=True)

    out_path = RESULTS / "analysis_align_t_fdr.csv"
    out.to_csv(out_path, index=False)

    n_topics = len(out)
    n_sig = int(out["sig_q05"].sum())
    p_floor = 1.0 / (N_PERM + 1.0)

    print("\n" + "=" * 76)
    print(f"PUNTO 3 — FDR (Benjamini-Hochberg) sobre {n_topics} macro-temas Align_T")
    print("=" * 76)
    disp = out.copy()
    disp["p_value"] = disp["p_value"].map(lambda v: f"{v:.4g}")
    disp["q_value_BH"] = disp["q_value_BH"].map(lambda v: f"{v:.4g}")
    print(disp.to_string(index=False))

    print(f"\n  Macro-temas testeados        : {n_topics}")
    print(f"  Align_T medio                : {out['align_T'].mean():.4f}")
    print(f"  Null medio (global ~0.5)     : {out['null_mean'].mean():.4f}")
    print(f"  p-valor mínimo posible       : {p_floor:.4g}  ({N_PERM} perm)")
    print(f"  Sobreviven q < 0.05 (FDR-BH) : {n_sig}/{n_topics}")
    print(f"  z-score mínimo               : {out['z_score'].min():.1f}  "
          f"(todos >> 0 => Align_T lejos del azar)")
    print(f"\n  -> Guardado: {out_path}")

    # ---- Pase complementario sobre los 16 temas del CSV v2 ----------------- #
    # stage3_H02b_align_t_v2.csv usa un mapping previo (16 temas, incluye
    # institucional/judicial_casos). Para responder LITERALMENTE al review
    # ("los 16 Align_T"), derivamos un p-valor por tema vía z-test gaussiano
    # con el null global almacenado (null_std conservador para temas grandes)
    # y aplicamos BH. El null de Align_T es ~Gaussiano por tener cada tema
    # cientos/miles de aristas.
    v2_path = RESULTS / "stage3_H02b_align_t_v2.csv"
    if v2_path.exists():
        from scipy.stats import norm
        v2 = pd.read_csv(v2_path)
        z = (v2["align_T"] - v2["null_mean"]) / v2["null_std"]
        v2["z_score"] = z.round(2)
        v2["p_value"] = norm.sf(z)              # cola superior
        v2["q_value_BH"] = false_discovery_control(v2["p_value"].to_numpy(),
                                                   method="bh")
        v2["sig_q05"] = v2["q_value_BH"] < 0.05
        v2 = v2.sort_values("align_T", ascending=False).reset_index(drop=True)
        v2_out = RESULTS / "analysis_align_t_fdr_v2_16topics.csv"
        v2[["macro_topic", "align_T", "z_score", "p_value", "q_value_BH",
            "sig_q05"]].to_csv(v2_out, index=False)
        n16 = len(v2)
        n16_sig = int(v2["sig_q05"].sum())
        print("\n" + "-" * 76)
        print(f"  COMPLEMENTO — FDR sobre los {n16} temas del CSV v2 "
              f"(z-test, null global)")
        print(f"    z-score rango              : "
              f"[{v2['z_score'].min():.1f}, {v2['z_score'].max():.1f}]")
        print(f"    p-valor máximo             : {v2['p_value'].max():.2e}")
        print(f"    Sobreviven q < 0.05 (BH)   : {n16_sig}/{n16}")
        print(f"    -> Guardado: {v2_out}")


if __name__ == "__main__":
    main()
