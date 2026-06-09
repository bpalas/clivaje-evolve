"""
scripts/verify_eigenvector.py
=============================
Verificación M2b: el eje de clivaje es el eigenvector del MAYOR eigenvalor
ALGEBRAICO de A (que maximiza x^T A x). El código histórico usaba `which='LM'`
(mayor MAGNITUD), que coincide con el algebraico solo si λ_max ≥ |λ_min|.

Este script confirma sobre TODOS los snapshots del grafo real (parquet
versionado) si esa condición se cumple. Si se cumple en todos, cambiar
`'LM'` → `'LA'` es invariante y los resultados de estabilidad ya publicados
son correctos.

Uso:  python scripts/verify_eigenvector.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from graph.builder import build_snapshots, sparse_adjacency_matrix  # noqa: E402


def main() -> None:
    parquet = EXP / "results" / "stage0_clean.parquet"
    if not parquet.exists():
        raise SystemExit(f"falta {parquet}")

    df = pd.read_parquet(parquet)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)

    n_diff = 0
    n_ok = 0
    for p, G in sorted(snaps.items()):
        if G.number_of_nodes() < 5:
            continue
        A, _ = sparse_adjacency_matrix(G)
        ev = np.linalg.eigvalsh(A.toarray())
        lam_max, lam_min = ev[-1], ev[0]
        # 'LM' devuelve el de mayor |λ|; 'LA' el mayor algebraico (λ_max).
        # Coinciden sii λ_max >= |λ_min|.
        if lam_max >= abs(lam_min):
            n_ok += 1
        else:
            n_diff += 1
            print(f"  DIFIERE {p}: λ_max={lam_max:.3f}  λ_min={lam_min:.3f}  "
                  f"(|λ_min| domina)")

    print(f"\n  snapshots OK (λ_max ≥ |λ_min|, LM==LA): {n_ok}")
    print(f"  snapshots donde LM ≠ LA               : {n_diff}")
    if n_diff == 0:
        print("\n  ✓ 'LM' == 'LA' en todos los snapshots: el cambio es invariante\n"
              "    y los resultados de estabilidad ya publicados son correctos.")
    else:
        print(f"\n  ✗ En {n_diff} snapshot(s) el eje se tomó del modo equivocado:\n"
              "    re-correr stages 1 y 4 tras cambiar 'LM' -> 'LA'.")


if __name__ == "__main__":
    main()
