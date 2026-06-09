"""
tests/test_invariants.py
========================
Verifica las identidades estructurales del Apéndice de Derivaciones
(maths/derivaciones.md, D1-D4) sobre un grafo de juguete con partición
conocida, atando la matemática al código (polarizing_core, structural).

Protege contra regresiones del factor 2 (M3) y de la descomposición nodal.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core.polarizing_core import compute_polarizing_core   # noqa: E402
from metrics.structural import compute_structural_metrics  # noqa: E402


def _toy():
    """4 nodos, x=[+1,+1,-1,-1]. S=4 satisfechas, Phi=1 frustrada, |E|=5."""
    x = np.array([1, 1, -1, -1])
    A = np.zeros((4, 4))
    edges = [(0, 1, +1),   # intra +  satisfecha
             (2, 3, +1),   # intra +  satisfecha
             (0, 2, -1),   # inter -  satisfecha
             (1, 2, -1),   # inter -  satisfecha
             (0, 3, +1)]   # inter +  FRUSTRADA
    for i, j, s in edges:
        A[i, j] = A[j, i] = s
    return A, x


def test_d1_factor_dos():
    """D1: x^T A x = 2 * sum_{i<j} A_ij x_i x_j = 2*Pol."""
    A, x = _toy()
    xtax = float(x @ (A @ x))
    pol_edges = sum(A[i, j] * x[i] * x[j] for i in range(4) for j in range(i + 1, 4))
    assert pol_edges == 3.0          # S - Phi = 4 - 1
    assert xtax == 2 * pol_edges     # factor 2 exacto


def test_d2_descomposicion_nodal():
    """D2: p(i) = x_i (A x)_i, y coincide con el p_obs del código."""
    A, x = _toy()
    core = compute_polarizing_core(A, x, ["a", "b", "c", "d"], n_perm=10, seed=1)
    p_manual = x * (A @ x)
    assert np.allclose(core.p_obs, p_manual)
    # nodo 0: coh=2 (01+, 02-), fru=1 (03+) -> p=1
    assert core.p_obs[0] == 1.0


def test_d3_frustracion():
    """D3: F = Phi = 1; la fracción del código = Phi/|E| = 1/5."""
    A, x = _toy()
    m = compute_structural_metrics(x, A)
    assert m["n_inter_pos"] + m["n_intra_neg"] == 1     # Phi = 1 arista frustrada
    assert abs(m["frustration"] - 1 / 5) < 1e-9         # Phi / |E|


def test_d4_pnorm_acotado():
    """D4: p_norm = p(i)/g(i) ∈ [-1, 1]."""
    A, x = _toy()
    p = x * (A @ x)
    g = np.abs(A).sum(axis=1)            # grado de implicación (todos no-neutrales)
    pnorm = p / g
    assert np.all(pnorm >= -1 - 1e-9) and np.all(pnorm <= 1 + 1e-9)


if __name__ == "__main__":
    test_d1_factor_dos()
    test_d2_descomposicion_nodal()
    test_d3_frustracion()
    test_d4_pnorm_acotado()
    print("OK - invariantes D1-D4 verificados contra el codigo.")
