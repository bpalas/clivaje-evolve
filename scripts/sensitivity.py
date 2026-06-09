"""
scripts/sensitivity.py
======================
Análisis de sensibilidad del parámetro beta (regularización de tamaño en PCD).
Corre PCD sobre todos los snapshots con beta in {0.005, 0.01, 0.05} y reporta
cómo varían POL, BAL, SIZE y NMI(PCD,Eigensign).

Demuestra robustez de los hallazgos ante la elección de beta.
Salida: results/sensitivity_beta.csv + tabla resumen.
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.loader        import load_edges_csc
from graph.builder      import build_snapshots, sparse_adjacency_matrix
from detectors.pcd      import run_pcd, run_eigensign
from metrics.structural import compute_aronsson_metrics, compare_partitions

EDGES = r"D:/github/csc 2026/edgelists/edgelist_grande_full.csv"
RESULTS = ROOT / "results"

BETAS = [0.005, 0.01, 0.05]
K_MIN = 3
ALPHA = 1.0


def main():
    print("Cargando corpus...")
    df = load_edges_csc(EDGES, confianza={"alta", "media"}, drop_neutral=True)

    print("Construyendo snapshots...")
    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=K_MIN)

    # Pre-computar matrices una sola vez
    matrices = {}
    for period, G in snaps.items():
        if G.number_of_nodes() >= 5 and G.number_of_edges() >= 5:
            matrices[period] = sparse_adjacency_matrix(G)

    rows = []
    for beta in BETAS:
        print(f"\n=== beta = {beta} ===")
        pol_list, bal_list, size_list, nmi_list = [], [], [], []

        for period, (A_s, nodes) in matrices.items():
            res_pcd = run_pcd(A_s, nodes, alpha=ALPHA, beta=beta,
                              n_restarts=10, max_iter=50, seed=42)
            res_eig = run_eigensign(A_s, nodes, seed=42)

            m = compute_aronsson_metrics(res_pcd.x, A_s, alpha=ALPHA)
            comp = compare_partitions(res_pcd.x, res_eig.x)

            pol_list.append(m["POL"])
            bal_list.append(m["BAL"])
            size_list.append(m["SIZE"])
            nmi_list.append(comp["NMI"])

        rows.append({
            "beta":        beta,
            "POL_mean":    round(np.mean(pol_list), 3),
            "POL_std":     round(np.std(pol_list), 3),
            "BAL_mean":    round(np.mean(bal_list), 3),
            "SIZE_mean":   round(np.mean(size_list), 1),
            "SIZE_std":    round(np.std(size_list), 1),
            "NMI_mean":    round(np.mean(nmi_list), 3),
        })
        print(f"  POL={np.mean(pol_list):.3f}  BAL={np.mean(bal_list):.3f}  "
              f"SIZE={np.mean(size_list):.1f}  NMI={np.mean(nmi_list):.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "sensitivity_beta.csv", index=False)
    print(f"\nGuardado: {RESULTS / 'sensitivity_beta.csv'}")
    print("\n=== RESUMEN ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
