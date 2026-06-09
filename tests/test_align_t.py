"""
tests/test_align_t.py
=====================
Verifica la versión CANÓNICA de Align_T (fracción de aristas, Cap. 5):

    Align_T(τ) = (N⁺_intra + N⁻_inter) / |E(G_τ)|

respecto a una bipartición global. Protege contra regresión hacia la
versión obsoleta (correlación de eigenvectores) que quedó sin resultado.

Correr:  python -m pytest experiments/tests/test_align_t.py
"""

import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics.alignment import (  # noqa: E402
    compute_align_T_edges,
    align_T_global_edges,
    null_model_align_T_edges,
)


def _toy_graph():
    """Grafo de juguete con partición y Align_T conocidos."""
    G = nx.Graph()
    G.add_edge("A", "B", sign=1)    # intra(+,+) positiva  -> alineada
    G.add_edge("C", "D", sign=1)    # intra(-,-) positiva  -> alineada
    G.add_edge("A", "C", sign=-1)   # inter negativa       -> alineada
    G.add_edge("A", "D", sign=1)    # inter positiva       -> NO alineada
    G.add_edge("A", "E", sign=-1)   # E neutral            -> excluida
    partition = {"A": 1, "B": 1, "C": -1, "D": -1, "E": 0}
    return G, partition


def test_edge_fraction_formula():
    G, part = _toy_graph()
    r = compute_align_T_edges(G, part)
    assert r["n_intra"] == 2
    assert r["n_inter"] == 2
    assert r["n_total"] == 4          # la arista hacia el neutral E se excluye
    assert abs(r["align_T"] - 0.75) < 1e-9      # 3 de 4 aristas alineadas
    assert abs(r["cc_neg_inter"] - 0.5) < 1e-9  # 1 de 2 inter es negativa


def test_neutral_edges_excluded():
    """Una arista con un extremo neutral no entra en el conteo."""
    G = nx.Graph()
    G.add_edge("A", "Z", sign=1)      # Z neutral
    r = compute_align_T_edges(G, {"A": 1, "Z": 0})
    assert r["n_total"] == 0
    assert r["align_T"] is None


def test_global_is_simple_mean():
    """El Align_T global es el promedio simple de los temas (no ponderado)."""
    G, part = _toy_graph()
    G2 = nx.Graph()
    G2.add_edge("A", "B", sign=1)     # única arista, intra positiva -> align=1.0
    out = align_T_global_edges({"t1": G, "t2": G2}, part)
    assert abs(out["per_topic"]["t1"] - 0.75) < 1e-9
    assert abs(out["per_topic"]["t2"] - 1.0) < 1e-9
    assert abs(out["align_T_global"] - (0.75 + 1.0) / 2) < 1e-9


def test_null_model_centers_near_half():
    """Bajo permutación de signos, Align_T tiende a ~0.5."""
    G, part = _toy_graph()
    nm = null_model_align_T_edges({"t1": G}, part, n_perm=500, seed=42)
    assert nm["observed"] is not None
    assert 0.35 < nm["null_mean"] < 0.65


if __name__ == "__main__":
    test_edge_fraction_formula()
    test_neutral_edges_excluded()
    test_global_is_simple_mean()
    test_null_model_centers_near_half()
    print("OK — todos los tests de Align_T (fracción de aristas) pasan.")
