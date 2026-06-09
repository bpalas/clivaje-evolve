"""
scripts/subgraph_benchmark_temporal.py
======================================
Framework de comparacion de subgrafos a lo largo del tiempo (re-scope conservador).

Generaliza graph_benchmark.py (que solo cubria 2021-H2) a los 25 cortes semestrales,
con tres cambios del re-scope:
  - Nucleo definido por k-core (degeneracion) en vez del plano grado x pureza (p_norm).
  - Agrega G_neutrales (subgrafo inducido por los nodos neutrales de PCD).
  - Solo metricas ESTABLECIDAS (Aronsson POL/CC± + Fraxanet antagonism/SAI/frustracion).

Para cada periodo t y cada subgrafo, reporta dos lecturas:
  (a) PROPIA  : se corre PCD sobre el subgrafo -> metricas de su polarizacion interna.
  (b) GLOBAL  : Align_T = fraccion de aristas del subgrafo que respetan la biparticion
                global del periodo (eje de clivaje del periodo completo).

Subgrafos por periodo:
  G_entero      toda la red del periodo
  G_nucleo      k*-core del subgrafo de nodos NO neutrales (k* = degeneracion)
  G_periferia   nodos no neutrales fuera del nucleo de orden alto
  G_neutrales   subgrafo inducido por los nodos neutrales de PCD
  G_tema:<m>    subgrafo de cada macro-tema (16 categorias)

Salida:
  results/subgraph_benchmark_temporal.csv   (formato largo: periodo x subgrafo x metricas)
  results/subgraph_stability_temporal.csv   (NMI/ARI entre particiones de periodos consecutivos)

Uso:
  python scripts/subgraph_benchmark_temporal.py                 # todos los periodos
  python scripts/subgraph_benchmark_temporal.py --limit 2       # solo 2 periodos (test)
  python scripts/subgraph_benchmark_temporal.py --restarts 5    # PCD mas rapido
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from graph.builder      import build_signed_graph, sparse_adjacency_matrix
from detectors.pcd      import run_pcd
from metrics.structural import (
    compute_aronsson_metrics,
    compute_structural_metrics,
    compare_partitions,
)
from metrics.alignment  import compute_align_T_edges

RESULTS = ROOT / "results"
DATA    = RESULTS / "stage0_with_macrotopics.parquet"

# Parametros preregistrados (ver experiments/README.md)
ALPHA, BETA, SEED = 1.0, 0.01, 42
KMIN_FULL, KMIN_TOPIC = 3, 2


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def global_partition_dict(res) -> dict:
    """PCDResult -> {nodo: -1/0/+1} (desde res.x, alineado con res.nodes)."""
    return {res.nodes[i]: int(res.x[i]) for i in range(len(res.nodes))}


def kcore_nodes(G_full: nx.Graph, gpart: dict) -> tuple[set, set, int]:
    """
    Nucleo por k-core sobre el subgrafo de nodos NO neutrales (math_nmi_kcore B.1).
    Devuelve (nodos_nucleo, nodos_periferia_no_neutral, k_estrella).
    """
    non_neutral = [n for n in G_full.nodes() if gpart.get(n, 0) != 0]
    H = G_full.subgraph(non_neutral).copy()
    H.remove_edges_from(nx.selfloop_edges(H))
    if H.number_of_nodes() == 0 or H.number_of_edges() == 0:
        return set(), set(non_neutral), 0
    core_num = nx.core_number(H)
    k_star = max(core_num.values()) if core_num else 0
    nucleo = {n for n, c in core_num.items() if c >= k_star and k_star > 0}
    periferia = set(non_neutral) - nucleo
    return nucleo, periferia, k_star


def degeneracy(G: nx.Graph) -> int:
    """k* = mayor k con k-core no vacio (degeneracion del subgrafo)."""
    H = G.copy()
    H.remove_edges_from(nx.selfloop_edges(H))
    if H.number_of_edges() == 0:
        return 0
    cn = nx.core_number(H)
    return max(cn.values()) if cn else 0


def subgraph_row(period: str, name: str, G: nx.Graph,
                 gpart: dict, restarts: int) -> dict | None:
    """
    Una fila del benchmark para un subgrafo G.
    Mide (a) polarizacion PROPIA (PCD sobre G) y (b) Align_T vs eje GLOBAL del periodo.
    """
    n, m = G.number_of_nodes(), G.number_of_edges()
    if n < 5 or m < 5:
        return None

    n_neg = sum(1 for _, _, d in G.edges(data=True) if d["sign"] < 0)
    density = 2 * m / (n * (n - 1)) if n > 1 else 0.0

    row = {
        "period":   period,
        "subgraph": name,
        "n":        n,
        "m":        m,
        "pct_neg":  round(n_neg / m, 3) if m else 0.0,
        "density":  round(density, 4),
        "k_core":   degeneracy(G),
    }

    A_s, nodes = sparse_adjacency_matrix(G)

    # (a) Lectura PROPIA: PCD sobre el subgrafo
    try:
        res = run_pcd(A_s, nodes, alpha=ALPHA, beta=BETA,
                      n_restarts=restarts, max_iter=50, seed=SEED)
        aron = compute_aronsson_metrics(res.x, A_s, alpha=ALPHA)
        stru = compute_structural_metrics(res.x, A_s)
        row.update({
            "POL":         aron["POL"],
            "BAL":         aron["BAL"],
            "CC_pos":      aron["CC_pos"],
            "CC_neg":      aron["CC_neg"],
            "antagonism":  stru["antagonism"],
            "alignment":   stru["alignment"],
            "sai":         stru["sai"],
            "frustration": stru["frustration"],
        })
    except Exception as e:
        print(f"    [warn] PCD propia fallo en {name}: {e}")

    # (b) Lectura GLOBAL: fraccion de aristas que respetan el eje del periodo
    try:
        al = compute_align_T_edges(G, gpart)
        row["align_T_global"] = (round(al["align_T"], 4)
                                 if al["align_T"] is not None else None)
        row["n_edges_assigned"] = al["n_total"]   # aristas con ambos extremos no neutrales
    except Exception as e:
        print(f"    [warn] Align_T global fallo en {name}: {e}")

    return row


# --------------------------------------------------------------------------- #
# Loop principal
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--limit", type=int, default=None,
                    help="procesar solo los primeros N periodos (test)")
    ap.add_argument("--restarts", type=int, default=10,
                    help="reinicios de PCD (default 10, preregistrado)")
    args = ap.parse_args()

    print(f"[load] {args.data}")
    df = pd.read_parquet(args.data)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # Columna de periodo semestral
    df["period"] = (df["date"].dt.year.astype(str) + "-H"
                    + np.where(df["date"].dt.month <= 6, "1", "2"))

    topic_col = "macro_topic" if "macro_topic" in df.columns else "topic"
    macro_topics = sorted(t for t in df[topic_col].dropna().unique() if str(t) != "nan")
    periods = sorted(df["period"].unique())
    if args.limit:
        periods = periods[:args.limit]
    print(f"[info] {len(periods)} periodos · {len(macro_topics)} macro-temas "
          f"· columna tema = '{topic_col}'")

    rows = []
    partitions = {}   # period -> (gpart dict, nodes set) para estabilidad

    for period in periods:
        dfp = df[df["period"] == period]
        print(f"\n=== {period}  ({len(dfp):,} aristas) ===")

        G_full = build_signed_graph(dfp, sign_rule="sum", k_min=KMIN_FULL)
        if G_full.number_of_nodes() < 5:
            print("  [skip] red demasiado chica")
            continue

        A_s, nodes = sparse_adjacency_matrix(G_full)
        res = run_pcd(A_s, nodes, alpha=ALPHA, beta=BETA,
                      n_restarts=args.restarts, max_iter=50, seed=SEED)
        gpart = global_partition_dict(res)
        partitions[period] = gpart

        # --- subgrafos estructurales ---
        nucleo, periferia, k_star = kcore_nodes(G_full, gpart)
        neutrales = {n for n in G_full.nodes() if gpart.get(n, 0) == 0}
        print(f"  PCD: B1={int((res.x==1).sum())} B2={int((res.x==-1).sum())} "
              f"N={int((res.x==0).sum())} · nucleo k*={k_star} (|{len(nucleo)}|)")

        subgraphs = {
            "G_entero":    G_full,
            "G_nucleo":    G_full.subgraph(nucleo).copy(),
            "G_periferia": G_full.subgraph(periferia).copy(),
            "G_neutrales": G_full.subgraph(neutrales).copy(),
        }

        # --- subgrafos por macro-tema ---
        for mt in macro_topics:
            sub = dfp[dfp[topic_col] == mt][["actor_1", "actor_2", "sign"]]
            if len(sub) < 2 * KMIN_TOPIC:
                continue
            subgraphs[f"G_tema:{mt}"] = build_signed_graph(
                sub, sign_rule="sum", k_min=KMIN_TOPIC)

        for name, G in subgraphs.items():
            r = subgraph_row(period, name, G, gpart, args.restarts)
            if r is not None:
                rows.append(r)

    # --- guardar benchmark ---
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "subgraph_benchmark_temporal.csv"
    out.to_csv(out_path, index=False)
    print(f"\n[OK] {len(out)} filas -> {out_path}")

    # --- estabilidad temporal NMI/ARI entre periodos consecutivos ---
    stab = []
    ordered = [p for p in periods if p in partitions]
    for a, b in zip(ordered, ordered[1:]):
        pa, pb = partitions[a], partitions[b]
        common = [n for n in pa if n in pb]
        if len(common) < 5:
            continue
        xa = np.array([pa[n] for n in common])
        xb = np.array([pb[n] for n in common])
        cmp = compare_partitions(xa, xb)
        union = set(pa) | set(pb)
        stab.append({
            "from": a, "to": b,
            "n_common": len(common),
            "retention": round(len(common) / len(union), 3),
            "NMI": cmp["NMI"], "ARI": cmp["ARI"],
            "pct_agreement": cmp["pct_agreement"],
        })
    stab_df = pd.DataFrame(stab)
    stab_path = RESULTS / "subgraph_stability_temporal.csv"
    stab_df.to_csv(stab_path, index=False)
    if len(stab_df):
        print(f"[OK] estabilidad: NMI medio={stab_df['NMI'].mean():.3f} "
              f"ARI medio={stab_df['ARI'].mean():.3f} -> {stab_path}")

    # --- resumen rapido en consola: promedios por tipo de subgrafo ---
    if len(out):
        out["kind"] = out["subgraph"].str.split(":").str[0]
        print("\n=== Promedios por tipo de subgrafo (sobre todos los periodos) ===")
        cols = ["n", "m", "density", "k_core", "POL", "CC_neg",
                "frustration", "align_T_global"]
        cols = [c for c in cols if c in out.columns]
        print(out.groupby("kind")[cols].mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
