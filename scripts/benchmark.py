"""
scripts/benchmark.py
====================
Cronometra cada componente del pipeline para decidir CON DATOS si algún stage
necesita otro motor de cómputo (numba / vectorización / JAX) o si scipy/numpy
es suficiente. Evita optimización prematura.

Corre sobre el sample por defecto (rápido). Para medir a escala real, pasar el
parquet limpio: --edges ../results/stage0_clean.parquet

Uso:
    python scripts/benchmark.py [--edges <csv|parquet>] [--n-perm 200]

Salida: tabla de tiempos por componente + identificación del cuello de botella,
y CSV en results/benchmark_timing.csv.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_ROOT / "src"))

for _s in (sys.stdout, sys.stderr):       # UTF-8 en Windows
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from data.loader import load_edges_csc, load_edges                 # noqa: E402
from graph.builder import build_snapshots, sparse_adjacency_matrix  # noqa: E402
from detectors.pcd import run_pcd                                   # noqa: E402
from core.polarizing_core import compute_polarizing_core           # noqa: E402
from metrics.temporal import compute_temporal_stability, compute_d_eff  # noqa: E402

DEFAULT_EDGES = str(EXP_ROOT.parent / "data" / "sample" / "edgelist_sample.csv")


class Timer:
    def __init__(self):
        self.rows = []

    def time(self, label, fn, scale_note=""):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        self.rows.append({"componente": label, "segundos": round(dt, 4),
                          "nota": scale_note})
        print(f"  {label:<34} {dt:8.3f} s   {scale_note}")
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default=DEFAULT_EDGES)
    ap.add_argument("--n-perm", type=int, default=200,
                    help="permutaciones del null model (se extrapola a 1000)")
    args = ap.parse_args()

    print(f"\n=== BENCHMARK ===  edges={Path(args.edges).name}  n_perm={args.n_perm}\n")
    t = Timer()

    # 0. Carga
    path = Path(args.edges)
    if path.suffix == ".parquet":
        df = t.time("load (parquet)", lambda: pd.read_parquet(path))
    else:
        loader = (load_edges_csc if "from_node_label" in
                  pd.read_csv(path, nrows=1).columns else load_edges)
        df = t.time("load + normalize", lambda: loader(path))

    # 1. Snapshots
    snaps = t.time("build_snapshots", lambda: build_snapshots(
        df, window="semester", sign_rule="sum", k_min=3))
    snaps = {p: G for p, G in snaps.items() if G.number_of_nodes() >= 5}
    mats = {p: sparse_adjacency_matrix(G) for p, G in snaps.items()}
    biggest = max(mats, key=lambda p: mats[p][0].shape[0])
    A_big, nodes_big = mats[biggest]
    print(f"    ({len(snaps)} snapshots; mayor = {biggest}, n={A_big.shape[0]})")

    # 2. PCD sobre todos los snapshots
    def pcd_all():
        return [run_pcd(A, nd, n_restarts=10, seed=42) for A, nd in mats.values()]
    parts = t.time("PCD x todos los snapshots", pcd_all)

    # 3. Null model del núcleo (el probable cuello) sobre el snapshot mayor
    x_big = parts[list(mats).index(biggest)].x
    t.time(f"núcleo null model (n_perm={args.n_perm})",
           lambda: compute_polarizing_core(A_big.toarray(), x_big, nodes_big,
                                            n_perm=args.n_perm, seed=42),
           scale_note=f"x{1000/args.n_perm:.0f} -> 1000 perm")

    # 4. Estabilidad temporal + D_eff
    t.time("estabilidad temporal (eigvec)",
           lambda: compute_temporal_stability(mats))
    t.time("D_eff x snapshots",
           lambda: [compute_d_eff(A) for A, _ in mats.values()])

    # Resumen
    df_t = pd.DataFrame(t.rows)
    out = EXP_ROOT / "results" / "benchmark_timing.csv"
    df_t.to_csv(out, index=False)
    cuello = df_t.loc[df_t["segundos"].idxmax()]
    print(f"\n  Cuello de botella: '{cuello['componente']}' "
          f"({cuello['segundos']} s)")
    print(f"  -> Guardado: {out}")
    print("\n  Lectura: si el cuello es el null model, la palanca es vectorizar/")
    print("  paralelizar permutaciones (numba/joblib), NO cambiar de framework.\n")


if __name__ == "__main__":
    main()
