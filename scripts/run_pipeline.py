"""
scripts/run_pipeline.py
=======================
Pipeline principal. Corre los 6 pasos sobre el corpus chileno.

Uso:
    python scripts/run_pipeline.py --edges data/edges.csv --pipeline P2

Pasos:
    1. Cargar aristas (loader.py)
    2. Construir redes: G_total, G_τ, G_t (builder.py)
    3. Detectar comunidades: PCD / FAULTANA / EigenSign (detectors/)
    4. Alineación temática: Align_T + null model (alignment.py)
    5. Núcleo polarizante: p(i), null model, taxonomía (polarizing_core.py)
    6. Guardar resultados en results/ y figures/
"""

import argparse
import json
import yaml
from pathlib import Path

import numpy as np
import pandas as pd

# -- Imports internos -------------------------------------------------------- #
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.loader import load_edges, summary
from graph.builder import build_signed_graph, build_topic_graphs, build_snapshots, adjacency_matrix
from detectors.pcd import run_pcd, partition_vector
from metrics.alignment import compute_d_eff, compute_align_T, null_model_align_T
from core.polarizing_core import compute_polarizing_core


# ---- Directorios de salida ------------------------------------------------- #
RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "figures"


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de clivajes políticos")
    parser.add_argument("--edges", required=True, help="Ruta al archivo de aristas (CSV o parquet)")
    parser.add_argument("--pipeline", default="P2", help="ID del pipeline (P1-P5)")
    parser.add_argument("--config", default="config/pipelines.yaml")
    parser.add_argument("--min-date", default=None, help="Fecha mínima YYYY-MM-DD")
    parser.add_argument("--max-date", default=None, help="Fecha máxima YYYY-MM-DD")
    parser.add_argument("--k-threshold", type=float, default=1.0,
                        help="Umbral null model: τ = μ₀ + k·σ₀ (default: 1.0)")
    parser.add_argument("--n-perm", type=int, default=1000,
                        help="Iteraciones null model (default: 1000)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_config(config_path: str, pipeline_id: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    defaults = cfg["defaults"]
    pipeline = cfg["pipelines"].get(pipeline_id, {})
    return {**defaults, **pipeline}


def main():
    args = parse_args()
    cfg = load_config(args.config, args.pipeline)
    print(f"\n{'='*60}")
    print(f"  Pipeline: {args.pipeline} — {cfg.get('name', '')}")
    print(f"  Detector: {cfg['detector']} · k={cfg.get('k', 2)}")
    print(f"  Align_T: {'Sí' if cfg.get('align_T') else 'No'}")
    print(f"{'='*60}\n")

    # ---------------------------------------------------------------- #
    # PASO 1 — Cargar aristas
    # ---------------------------------------------------------------- #
    print("\n[PASO 1] Cargando corpus de aristas...")
    df = load_edges(args.edges, min_date=args.min_date, max_date=args.max_date)
    summary(df)

    # ---------------------------------------------------------------- #
    # PASO 2 — Construir redes
    # ---------------------------------------------------------------- #
    print("\n[PASO 2] Construyendo redes...")
    k_min  = cfg.get("k_min_edges", 3)
    sign_rule = cfg.get("sign_rule", "sum")
    window = cfg.get("window", "semester")

    G_total = build_signed_graph(df, sign_rule=sign_rule, k_min=k_min)

    # Red política (referencia para Align_T)
    G_pol = build_signed_graph(
        df[df["topic"] == "politica"], sign_rule=sign_rule, k_min=k_min
    )

    # Redes temáticas (para H02)
    topic_graphs = build_topic_graphs(df, sign_rule=sign_rule, k_min=k_min)

    # Snapshots temporales (para H04)
    snapshots = build_snapshots(df, window=window, sign_rule=sign_rule, k_min=k_min)

    # ---------------------------------------------------------------- #
    # PASO 3 — Detección de comunidades sobre G_total
    # ---------------------------------------------------------------- #
    print("\n[PASO 3] Detectando comunidades...")
    k = cfg.get("k", 2)
    detector = cfg.get("detector", "pcd")

    A, nodes = adjacency_matrix(G_total)

    if detector == "pcd":
        result = run_pcd(G_total, k=k, seed=args.seed)
        x = partition_vector(result, nodes)

    elif detector == "eigensign":
        from detectors.eigensign import run_eigensign
        result = run_eigensign(G_total)
        x = result.x

    elif detector == "faultana":
        try:
            from detectors.faultana import run_faultana
            result = run_faultana(G_total)
            x = result.x
        except ImportError:
            print("[ERROR] FAULTANA no disponible. Usando PCD como fallback.")
            result = run_pcd(G_total, k=2, seed=args.seed)
            x = partition_vector(result, nodes)

    else:
        raise ValueError(f"Detector desconocido: {detector}")

    # Guardar partición
    partition_df = pd.DataFrame({
        "actor": nodes,
        "block": [result.partition[n] for n in nodes],
        "p_score": np.nan,   # se rellena en paso 5
    })

    # ---------------------------------------------------------------- #
    # PASO 4 — Alineación temática (H02)
    # ---------------------------------------------------------------- #
    if cfg.get("align_T", False):
        print("\n[PASO 4] Calculando Align_T...")
        topic_no_pol = {t: g for t, g in topic_graphs.items() if t != "politica"}

        align_result = null_model_align_T(
            G_total, G_pol, topic_no_pol,
            n_perm=args.n_perm, seed=args.seed
        )
        print(f"  Align_T observado : {align_result.get('observed', 'N/A'):.4f}")
        print(f"  Null (μ ± σ)      : {align_result.get('null_mean', 0):.4f} ± {align_result.get('null_std', 0):.4f}")
        print(f"  p-value           : {align_result.get('p_value', 'N/A'):.4f}")
        print(f"  H02 confirmada    : {'SÍ ✓' if align_result.get('h02_confirmed') else 'NO ✗'}")
    else:
        align_result = {}
        print("\n[PASO 4] Align_T desactivado para este pipeline.")

    # ---------------------------------------------------------------- #
    # PASO 5 — Núcleo polarizante (H03)
    # ---------------------------------------------------------------- #
    print("\n[PASO 5] Calculando núcleo polarizante...")
    core_result = compute_polarizing_core(
        A, x, nodes,
        k_threshold=args.k_threshold,
        n_perm=args.n_perm,
        seed=args.seed,
    )
    core_result.summary()

    # Actualizar p_score en partition_df
    partition_df["p_score"] = core_result.p_obs
    partition_df["role"] = partition_df["actor"].map(
        lambda a: core_result.roles.get(a, "unknown").value
    )

    # ---------------------------------------------------------------- #
    # PASO 6 — Guardar resultados
    # ---------------------------------------------------------------- #
    print("\n[PASO 6] Guardando resultados...")
    out_dir = RESULTS_DIR / "metrics" / args.pipeline
    out_dir.mkdir(parents=True, exist_ok=True)

    # Tabla de partición y roles
    partition_df.to_csv(out_dir / "partition.csv", index=False)

    # Métricas de H02
    if align_result:
        with open(out_dir / "align_T.json", "w") as f:
            json.dump({k: (v.tolist() if hasattr(v, "tolist") else v)
                       for k, v in align_result.items() if k != "null_dist"}, f, indent=2)

    # Resumen general
    summary_dict = {
        "pipeline": args.pipeline,
        "detector": detector,
        "k": k,
        "n_nodes": len(nodes),
        "n_edges": G_total.number_of_edges(),
        "core_size": len(core_result.core_nodes),
        "align_T": align_result.get("observed"),
        "align_T_pvalue": align_result.get("p_value"),
        "h02_confirmed": align_result.get("h02_confirmed"),
        "pcd_objective": getattr(result, "objective", None),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary_dict, f, indent=2, default=str)

    print(f"\n  Resultados guardados en: {out_dir}")
    print(f"  Archivos: partition.csv, align_T.json, summary.json")
    print(f"\n{'='*60}")
    print(f"  Pipeline {args.pipeline} completado.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
