"""
run.py — Pipeline principal de experimentos
============================================
Ejecuta las 5 etapas del análisis sobre el corpus de aristas signadas.

Uso rápido:
    python run.py --edges "D:/github/csc 2026/edgelists/edgelist_grande_full.csv"

Etapas:
    0  DATA PREP    — cargar, filtrar, guardar clean.parquet
    1  DETECCIÓN    — PCD + Eigensign sobre 25 snapshots semestrales (H01)
    2  NÚCLEO       — p(i) + null model + taxonomía 4 roles (H03)
    3  ALIGN_T      — alineación temática sin prefiltrado (H02b)
    4  TEMPORAL     — estabilidad eigenvectores + D_eff (H04)

Checkpointing: cada etapa verifica si su output ya existe y lo salta.
Para forzar re-ejecución de una etapa: --force-stage N

Parámetros preregistrados (no cambiar después de ver los datos):
    alpha=1.0, beta=0.01, n_restarts=10, n_perm=1000, k_threshold=1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---- Paths ----------------------------------------------------------------- #
ROOT      = Path(__file__).parent
SRC       = ROOT / "src"
RESULTS   = ROOT / "results"
FIGURES   = ROOT / "figures"
sys.path.insert(0, str(SRC))

# Windows: la consola usa cp1252 y los topics crudos traen acentos/unicode
# (y flechas → en los prints). Forzar UTF-8 en stdout Y stderr evita
# UnicodeEncodeError en los prints del pipeline.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from data.loader          import load_edges_csc, load_edges
from graph.builder        import build_snapshots, build_topic_graphs, \
                                 adjacency_matrix, sparse_adjacency_matrix
from detectors.pcd        import run_pcd, run_eigensign
from metrics.structural   import compute_aronsson_metrics, \
                                 compute_structural_metrics, compare_partitions
from metrics.alignment    import align_T_global_edges, null_model_align_T_edges
from metrics.temporal     import compute_temporal_stability, compute_d_eff
from core.polarizing_core import compute_polarizing_core


# ============================================================================ #
# CONFIGURACIÓN PREREGISTRADA                                                   #
# ============================================================================ #

CONFIG = {
    # Loader
    "confianza":       {"alta", "media"},
    "drop_neutral":    True,

    # Graph builder
    "k_min_global":    3,     # min aristas por par (G_global y snapshots)
    "k_min_topic":     2,     # más permisivo para redes temáticas pequeñas
    "sign_rule":       "sum", # "sum" | "majority"
    "window":          "semester",

    # Detección
    "alpha":           1.0,   # heurística 1/(k-1) para k=2
    "beta":            0.01,  # regularización de tamaño (análisis de sensibilidad: 0.005, 0.05)
    "n_restarts":      10,
    "max_iter":        50,
    "seed":            42,

    # Nucleo polarizante
    "n_perm":             1000,
    "k_threshold":        1.0,    # tau = mu_0 + 1*sigma_0 (null model)
    "nucleus_percentile": 80.0,   # top-20% por p_obs entre no-neutrales (preregistrado)

    # Align_T
    "min_edges_topic": 50,    # ignorar temas con < 50 aristas

    # Temporal
    "breakpoint":      "2019-H2",
}


# ============================================================================ #
# STAGE 0 — DATA PREP                                                           #
# ============================================================================ #

def stage0_data_prep(edges_path: str, force: bool = False) -> pd.DataFrame:
    out = RESULTS / "stage0_clean.parquet"

    if out.exists() and not force:
        print(f"\n[STAGE 0] OK Ya existe -> {out}")
        return pd.read_parquet(out)

    print("\n[STAGE 0] Cargando y limpiando corpus...")
    RESULTS.mkdir(parents=True, exist_ok=True)

    path = Path(edges_path)
    if "from_node_label" in pd.read_csv(path, nrows=1).columns:
        df = load_edges_csc(
            path,
            confianza=CONFIG["confianza"],
            drop_neutral=CONFIG["drop_neutral"],
        )
    else:
        df = load_edges(path, drop_neutral=CONFIG["drop_neutral"])

    df.to_parquet(out, index=False)
    print(f"  -> Guardado: {out}  ({len(df):,} aristas)")
    return df


# ============================================================================ #
# STAGE 1 — DETECCIÓN (H01: PCD vs Eigensign)                                  #
# ============================================================================ #

def stage1_detection(df: pd.DataFrame, force: bool = False) -> dict:
    out_dir = RESULTS / "stage1_detection"
    summary_path = out_dir / "H01_benchmark.csv"

    if summary_path.exists() and not force:
        print(f"\n[STAGE 1] OK Ya existe -> {summary_path}")
        return _load_stage1(out_dir)

    print("\n[STAGE 1] Detección de comunidades (25 snapshots × PCD + Eigensign)...")
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = build_snapshots(
        df,
        window=CONFIG["window"],
        sign_rule=CONFIG["sign_rule"],
        k_min=CONFIG["k_min_global"],
    )

    rows     = []
    matrices = {}   # {period: A_sparse}
    partitions_pcd = {}
    partitions_eig = {}

    for period, G in snapshots.items():
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        print(f"  {period}  nodos={n_nodes}  aristas={n_edges}", end=" ")

        if n_nodes < 5 or n_edges < 5:
            print("-> SKIP (red muy pequeña)")
            continue

        A_s, nodes = sparse_adjacency_matrix(G)
        matrices[period] = (A_s, nodes)

        # PCD
        res_pcd = run_pcd(
            A_s, nodes,
            alpha=CONFIG["alpha"],
            beta=CONFIG["beta"],
            n_restarts=CONFIG["n_restarts"],
            max_iter=CONFIG["max_iter"],
            seed=CONFIG["seed"],
        )
        # Eigensign
        res_eig = run_eigensign(A_s, nodes, seed=CONFIG["seed"])

        # Métricas Aronsson para cada detector
        m_pcd = compute_aronsson_metrics(res_pcd.x, A_s, alpha=CONFIG["alpha"])
        m_eig = compute_aronsson_metrics(res_eig.x, A_s, alpha=CONFIG["alpha"])

        # Comparación (H01)
        comp  = compare_partitions(res_pcd.x, res_eig.x)

        row = {
            "period":       period,
            "n_nodes":      n_nodes,
            "n_edges":      n_edges,
            # PCD
            "pcd_POL":      m_pcd["POL"],
            "pcd_BAL":      m_pcd["BAL"],
            "pcd_MAC":      m_pcd["MAC"],
            "pcd_MAO":      m_pcd["MAO"],
            "pcd_CC_pos":   m_pcd["CC_pos"],
            "pcd_CC_neg":   m_pcd["CC_neg"],
            "pcd_SIZE":     m_pcd["SIZE"],
            "pcd_obj":      res_pcd.objective,
            # Eigensign
            "eig_POL":      m_eig["POL"],
            "eig_BAL":      m_eig["BAL"],
            "eig_MAC":      m_eig["MAC"],
            "eig_MAO":      m_eig["MAO"],
            "eig_CC_pos":   m_eig["CC_pos"],
            "eig_CC_neg":   m_eig["CC_neg"],
            "eig_SIZE":     m_eig["SIZE"],
            # H01: concordancia entre detectores
            "h01_NMI":      comp["NMI"],
            "h01_ARI":      comp["ARI"],
            "h01_agreement":comp["pct_agreement"],
        }
        rows.append(row)
        partitions_pcd[period] = (res_pcd.x, nodes)
        partitions_eig[period] = (res_eig.x, nodes)

        print(f"-> POL={m_pcd['POL']:.3f}  NMI={comp['NMI']:.3f}")

    df_h01 = pd.DataFrame(rows)
    df_h01.to_csv(summary_path, index=False)
    print(f"\n  -> H01_benchmark.csv guardado ({len(df_h01)} periodos)")

    return {
        "df_h01": df_h01,
        "matrices": matrices,
        "partitions_pcd": partitions_pcd,
        "partitions_eig": partitions_eig,
    }


def _load_stage1(out_dir: Path) -> dict:
    return {"df_h01": pd.read_csv(out_dir / "H01_benchmark.csv")}


# ============================================================================ #
# STAGE 2 — NÚCLEO POLARIZANTE (H03)                                            #
# ============================================================================ #

def stage2_nucleus(stage1: dict, df: pd.DataFrame, force: bool = False) -> dict:
    out_dir     = RESULTS / "stage2_nucleus"
    summary_path = out_dir / "H03_node_scores.csv"

    if summary_path.exists() and not force:
        print(f"\n[STAGE 2] OK Ya existe -> {summary_path}")
        return {"df_h03": pd.read_csv(summary_path)}

    print(f"\n[STAGE 2] Núcleo polarizante (null model {CONFIG['n_perm']} perm × snapshots)...")
    out_dir.mkdir(parents=True, exist_ok=True)

    matrices     = stage1.get("matrices", {})
    partitions   = stage1.get("partitions_pcd", {})

    if not matrices:
        print("  [WARN] Stage 1 sin matrices en memoria — reconstruyendo snapshots...")
        snapshots = build_snapshots(
            df, window=CONFIG["window"],
            sign_rule=CONFIG["sign_rule"],
            k_min=CONFIG["k_min_global"],
        )
        for period, G in snapshots.items():
            if G.number_of_nodes() >= 5:
                A_s, nodes = sparse_adjacency_matrix(G)
                matrices[period] = (A_s, nodes)
                if period not in partitions:
                    res = run_pcd(A_s, nodes,
                                  alpha=CONFIG["alpha"], beta=CONFIG["beta"],
                                  n_restarts=CONFIG["n_restarts"],
                                  max_iter=CONFIG["max_iter"],
                                  seed=CONFIG["seed"])
                    partitions[period] = (res.x, nodes)

    all_rows = []

    for period, (A_s, nodes) in matrices.items():
        if period not in partitions:
            continue
        x, _ = partitions[period]

        print(f"  {period}  ({len(nodes)} nodos)...", end=" ", flush=True)

        # Convertir a denso para el null model (200×200 = trivial)
        A_dense = A_s.toarray()

        core = compute_polarizing_core(
            A_dense, x, nodes,
            k_threshold=CONFIG["k_threshold"],
            n_perm=CONFIG["n_perm"],
            seed=CONFIG["seed"],
            nucleus_percentile=CONFIG["nucleus_percentile"],
        )

        n_core = len(core.core_nodes)
        print(f"núcleo={n_core} nodos")

        for i, node in enumerate(nodes):
            all_rows.append({
                "period":   period,
                "actor":    node,
                "block":    int(x[i]),
                "p_obs":    float(core.p_obs[i]),
                "p_null_mean": float(core.p_null_mean[i]),
                "p_null_std":  float(core.p_null_std[i]),
                "tau":      float(core.tau[i]),
                "role":     core.roles.get(node, "unknown"),
            })

        # Guardar top núcleo por periodo
        period_safe = period.replace("-", "_")
        top_core = sorted(
            [(n, float(core.p_obs[nodes.index(n)])) for n in core.core_nodes],
            key=lambda t: -t[1]
        )
        pd.DataFrame(top_core, columns=["actor", "p_obs"]).to_csv(
            out_dir / f"nucleus_{period_safe}.csv", index=False
        )

    df_h03 = pd.DataFrame(all_rows)
    df_h03.to_csv(summary_path, index=False)
    print(f"\n  -> H03_node_scores.csv guardado ({len(df_h03)} filas)")

    return {"df_h03": df_h03}


# ============================================================================ #
# STAGE 3 — ALIGN_T (H02b)                                                      #
# ============================================================================ #

def stage3_align_t(df: pd.DataFrame, force: bool = False) -> dict:
    """
    Align_T canónico (fracción de aristas, Cap. 5):

        Align_T(τ) = (N⁺_intra + N⁻_inter) / |E(G_τ)|   respecto a la
        bipartición GLOBAL x de PCD sobre la red completa.

    El global es el promedio simple de los Align_T por macro-tema.
    Reemplaza la versión obsoleta por correlación de eigenvectores.
    """
    out = RESULTS / "stage3_H02b_align_t.csv"

    if out.exists() and not force:
        print(f"\n[STAGE 3] OK Ya existe -> {out}")
        return {"df_h02b": pd.read_csv(out)}

    print(f"\n[STAGE 3] Align_T por macro-tema (fracción de aristas, "
          f"null model {CONFIG['n_perm']} perm)...")
    RESULTS.mkdir(parents=True, exist_ok=True)

    from graph.builder import build_signed_graph, adjacency_matrix

    # 1. Bipartición GLOBAL con PCD sobre la red completa
    G_global = build_signed_graph(
        df, sign_rule=CONFIG["sign_rule"], k_min=CONFIG["k_min_global"]
    )
    A_g, nodes_g = adjacency_matrix(G_global)
    res = run_pcd(
        A_g, nodes_g,
        alpha=CONFIG["alpha"], beta=CONFIG["beta"],
        n_restarts=CONFIG["n_restarts"], max_iter=CONFIG["max_iter"],
        seed=CONFIG["seed"],
    )
    partition_global = {res.nodes[i]: int(res.x[i]) for i in range(len(res.nodes))}

    # 2. Agregar topics crudos a macro-temas (si existe el mapeo)
    df_macro = df.copy()
    # El mapeo topic->macro es un INPUT estático (no un output del run):
    # si --results-dir apunta a otro lado, caer a su ubicación canónica.
    mapping_path = RESULTS / "topic_macro_mapping.csv"
    if not mapping_path.exists():
        mapping_path = ROOT / "results" / "topic_macro_mapping.csv"
    if mapping_path.exists():
        m = pd.read_csv(mapping_path)
        topic2macro = dict(zip(m["topic"], m["macro_topic"]))
        df_macro["topic"] = df_macro["topic"].map(topic2macro).fillna("otro")
        print(f"  Macro-mapping aplicado ({len(topic2macro)} topics -> macro).")
    else:
        print("  [WARN] topic_macro_mapping.csv no encontrado -> usando topic crudo.")

    # Excluir 'politica' (referencia del eje) y el cajón 'otro'
    df_macro = df_macro[~df_macro["topic"].isin(["politica", "otro"])]

    topic_graphs = build_topic_graphs(
        df_macro, sign_rule=CONFIG["sign_rule"], k_min=CONFIG["k_min_topic"],
    )
    topic_graphs = {
        t: G for t, G in topic_graphs.items()
        if G.number_of_edges() >= CONFIG["min_edges_topic"]
    }
    print(f"  Macro-temas válidos (≥{CONFIG['min_edges_topic']} aristas): "
          f"{list(topic_graphs.keys())}")

    # 3. Align_T por tema + global + null model (versión canónica)
    detail = align_T_global_edges(topic_graphs, partition_global)
    result = null_model_align_T_edges(
        topic_graphs, partition_global,
        n_perm=CONFIG["n_perm"], seed=CONFIG["seed"],
    )

    rows = []
    for topic, r in detail["detail"].items():
        rows.append({
            "macro_topic":  topic,
            "align_T":      round(r["align_T"], 4),
            "n_intra":      r["n_intra"],
            "n_inter":      r["n_inter"],
            "n_total":      r["n_total"],
            "cc_neg_inter": round(r["cc_neg_inter"], 4),
            "null_mean":    result.get("null_mean"),
            "null_std":     result.get("null_std"),
        })
    df_h02b = pd.DataFrame(rows)
    df_h02b.to_csv(out, index=False)

    g = result.get("observed")
    print(f"\n  Align_T global (media de temas): {g:.4f}" if g is not None else "  Align_T global: N/A")
    print(f"  Null (μ ± σ)      : {result.get('null_mean', 0):.4f} ± {result.get('null_std', 0):.4f}")
    print(f"  p-value           : {result.get('p_value', 'N/A')}")
    print(f"  H02b confirmada   : {'SI' if result.get('h02_confirmed') else 'NO'}")
    print(f"  -> Guardado: {out}")

    return {"df_h02b": df_h02b, "result": result}


# ============================================================================ #
# STAGE 4 — ESTABILIDAD TEMPORAL (H04)                                          #
# ============================================================================ #

def stage4_temporal(stage1: dict, df: pd.DataFrame, force: bool = False) -> dict:
    out = RESULTS / "stage4_H04_stability.csv"

    if out.exists() and not force:
        print(f"\n[STAGE 4] OK Ya existe -> {out}")
        return {"df_h04": pd.read_csv(out)}

    print("\n[STAGE 4] Estabilidad temporal (eigenvector dominante de A)...")
    RESULTS.mkdir(parents=True, exist_ok=True)

    matrices = stage1.get("matrices", {})

    if not matrices:
        print("  [WARN] Reconstruyendo snapshots...")
        snapshots = build_snapshots(
            df, window=CONFIG["window"],
            sign_rule=CONFIG["sign_rule"],
            k_min=CONFIG["k_min_global"],
        )
        matrices = {
            p: sparse_adjacency_matrix(G)
            for p, G in snapshots.items()
            if G.number_of_nodes() >= 5
        }

    # Calcular D_eff por periodo
    d_eff_rows = []
    snap_matrices = {}  # {period: (A_s, nodes)} — alineado por nombre
    for period, (A_s, nodes) in sorted(matrices.items()):
        d_eff = compute_d_eff(A_s)
        d_eff_rows.append({"period": period, "D_eff": d_eff, "n_nodes": len(nodes)})
        snap_matrices[period] = (A_s, nodes)   # tupla (A, nodes)

    # Estabilidad eigenvector entre periodos consecutivos (alineado por nodo)
    stability = compute_temporal_stability(
        snap_matrices,
        breakpoint_period=CONFIG["breakpoint"],
    )
    stability.summary()

    # Combinar en un DataFrame
    df_deff = pd.DataFrame(d_eff_rows)
    df_corr = pd.DataFrame({
        "period":      stability.periods[:-1],
        "period_next": stability.periods[1:],
        "eigvec_corr": stability.correlations,
    })
    df_h04 = df_deff.merge(
        df_corr, on="period", how="left"
    )
    df_h04.to_csv(out, index=False)
    print(f"  -> Guardado: {out}")

    # Resumen MW
    if stability.mw_pvalue is not None:
        summary_stats = {
            "breakpoint":    stability.breakpoint,
            "mw_statistic":  stability.mw_statistic,
            "mw_pvalue":     stability.mw_pvalue,
            "mean_corr_all": float(np.mean(stability.correlations)),
        }
        with open(RESULTS / "stage4_H04_mw_test.json", "w") as f:
            json.dump(summary_stats, f, indent=2)

    return {"df_h04": df_h04, "stability": stability}


# ============================================================================ #
# ENTRY POINT                                                                   #
# ============================================================================ #

def parse_args():
    p = argparse.ArgumentParser(description="Pipeline de clivajes políticos")
    p.add_argument("--edges", required=True,
                   help="Ruta al edgelist CSV (formato csc-2026 o canónico)")
    p.add_argument("--stages", nargs="*", type=int, default=[0, 1, 2, 3, 4],
                   help="Etapas a correr (default: todas). Ej: --stages 0 1")
    p.add_argument("--force-stage", nargs="*", type=int, default=[],
                   help="Forzar re-ejecución de estas etapas aunque exista output")
    p.add_argument("--results-dir", default=None,
                   help="Directorio de salida (default: results/). Usar otro "
                        "para correr el sample E2E sin pisar los resultados reales.")
    return p.parse_args()


def main():
    args = parse_args()
    force_set = set(args.force_stage or [])

    # Permite redirigir la salida (p. ej. al correr el sample de test)
    global RESULTS
    if args.results_dir:
        RESULTS = Path(args.results_dir)
        RESULTS.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  PIPELINE — Clivajes en Redes Signadas de Élite Chilena")
    print(f"  Corpus: {args.edges}")
    print(f"  Etapas: {args.stages}")
    print("=" * 60)

    stage1_data = {}
    df = None

    if 0 in args.stages:
        df = stage0_data_prep(args.edges, force=0 in force_set)

    if 1 in args.stages:
        if df is None:
            df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
        stage1_data = stage1_detection(df, force=1 in force_set)

    if 2 in args.stages:
        if df is None:
            df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
        stage2_nucleus(stage1_data, df, force=2 in force_set)

    if 3 in args.stages:
        if df is None:
            df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
        stage3_align_t(df, force=3 in force_set)

    if 4 in args.stages:
        if df is None:
            df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
        stage4_temporal(stage1_data, df, force=4 in force_set)

    print("\n" + "=" * 60)
    print("  Pipeline completado.")
    print(f"  Resultados en: {RESULTS}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
