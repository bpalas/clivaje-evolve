"""
scripts/graph_benchmark.py
=========================
Benchmark estructural estilo literatura (Aronsson 2025, Tabla de datasets):
compara metricas estructurales sobre distintos subgrafos del mismo periodo.

Grafos comparados (2021-H2, peak de polarizacion):
  G_completo      toda la red del periodo
  G_nucleo        subgrafo inducido por el nucleo organizador (alto grado + alta pureza)
  G_periferia     subgrafo inducido por nodos marginales
  G_tema_X        subgrafos de los macro-temas mas polarizados

Metricas (todas comparables entre grafos):
  n, m            nodos, aristas
  pct_neg         fraccion de aristas negativas
  density         densidad de la red
  POL             polarizacion normalizada (xAx/|S|) con biparticion PCD
  frustration     fraccion de aristas que contradicen la biparticion
  CC_neg          coherencia externa (antagonismo inter-bloque)
  d_eff           dimensionalidad efectiva del espectro

Salida: results/graph_benchmark.csv + tabla LaTeX.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import networkx as nx

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.loader        import load_edges_csc
from graph.builder      import build_signed_graph, sparse_adjacency_matrix
from detectors.pcd      import run_pcd
from metrics.structural import compute_aronsson_metrics, compute_structural_metrics
from metrics.temporal   import compute_d_eff

EDGES   = r"D:/github/csc 2026/edgelists/edgelist_grande_full.csv"
RESULTS = ROOT / "results"
PERIOD  = "2021-H2"
PMIN, PMAX = "2021-07-01", "2021-12-31"


def metrics_for_graph(name, G, alpha=1.0, beta=0.01):
    """Corre PCD y computa todas las metricas estructurales sobre G."""
    if G.number_of_nodes() < 5 or G.number_of_edges() < 5:
        return None
    A_s, nodes = sparse_adjacency_matrix(G)
    res = run_pcd(A_s, nodes, alpha=alpha, beta=beta,
                  n_restarts=10, max_iter=50, seed=42)
    aron = compute_aronsson_metrics(res.x, A_s, alpha=alpha)
    stru = compute_structural_metrics(res.x, A_s)

    m = G.number_of_edges()
    n = G.number_of_nodes()
    n_neg = sum(1 for _, _, d in G.edges(data=True) if d["sign"] < 0)
    density = 2 * m / (n * (n - 1)) if n > 1 else 0

    return {
        "grafo":       name,
        "n":           n,
        "m":           m,
        "pct_neg":     round(n_neg / m, 3) if m else 0,
        "density":     round(density, 4),
        "POL":         aron["POL"],
        "BAL":         aron["BAL"],
        "frustration": stru["frustration"],
        "CC_neg":      aron["CC_neg"],
        "d_eff":       compute_d_eff(A_s),
    }


def main():
    df = load_edges_csc(EDGES, confianza={"alta", "media"}, drop_neutral=True)

    # Periodo 2021-H2
    dfp = df[(df["date"] >= PMIN) & (df["date"] <= PMAX)].copy()
    print(f"Aristas en {PERIOD}: {len(dfp):,}")

    rows = []

    # --- G_completo ---
    G_full = build_signed_graph(dfp, sign_rule="sum", k_min=3)
    rows.append(metrics_for_graph("G_completo", G_full))

    # --- G_nucleo y G_periferia (del plano grado x pureza) ---
    plane = pd.read_csv(RESULTS / "core_plane_2021H2.csv")
    nucleo_actors    = set(plane[plane["rol_plano"] == "nucleo_organizador"]["actor"])
    periferia_actors = set(plane[plane["rol_plano"].isin(["marginal", "periferia_leal"])]["actor"])

    G_nucleo = G_full.subgraph([n for n in G_full.nodes() if n in nucleo_actors]).copy()
    rows.append(metrics_for_graph("G_nucleo", G_nucleo))

    G_perif = G_full.subgraph([n for n in G_full.nodes() if n in periferia_actors]).copy()
    rows.append(metrics_for_graph("G_periferia", G_perif))

    # --- G por macro-tema (los mas polarizados) ---
    dfm = pd.read_parquet(RESULTS / "stage0_with_macrotopics.parquet")
    dfm = dfm[(dfm["date"] >= PMIN) & (dfm["date"] <= PMAX)]
    for tema in ["ddhh_conflicto", "acusacion_constitucional",
                 "pension_afp", "reforma_tributaria"]:
        sub = dfm[dfm["macro_topic"] == tema][["actor_1", "actor_2", "sign"]].copy()
        if len(sub) < 30:
            continue
        G_t = build_signed_graph(sub, sign_rule="sum", k_min=2)
        r = metrics_for_graph(f"G_tema:{tema}", G_t)
        if r:
            rows.append(r)

    out = pd.DataFrame([r for r in rows if r is not None])
    out.to_csv(RESULTS / "graph_benchmark.csv", index=False)

    print("\n=== BENCHMARK ESTRUCTURAL DE GRAFOS (2021-H2) ===\n")
    print(out.to_string(index=False))

    # Tabla LaTeX
    tex = out.to_latex(index=False, escape=True,
                       caption="Benchmark estructural de subgrafos (2021-H2).",
                       label="tab:graph_benchmark", float_format="%.3f")
    (RESULTS / "graph_benchmark.tex").write_text(tex, encoding="utf-8")
    print(f"\nGuardado: graph_benchmark.csv + .tex")


if __name__ == "__main__":
    main()
