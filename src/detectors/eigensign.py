"""
detectors/eigensign.py
======================
EigenSign — Bonchi et al. (2019). Baseline espectral.

Resuelve la relajación continua de 2PC:
    max  x^T A x / x^T x   →   eigenvector dominante de A

Ventaja: O(n²) y determinístico.
Limitación: no puede identificar nodos neutrales explícitamente
(todo nodo queda en B1 o B2 según el signo de su componente).
"""

import numpy as np
import networkx as nx
from dataclasses import dataclass


@dataclass
class EigenSignResult:
    partition: dict[str, int]   # nodo → 1 (B1) | 2 (B2)
    x: np.ndarray               # vector continuo (eigenvector)
    lambda_max: float           # eigenvalor máximo
    p_eig: float                # polarización espectral = λ_max / n


def run_eigensign(G: nx.Graph) -> EigenSignResult:
    """
    Detecta bipartición mediante el eigenvector dominante de A.

    Nota: EigenSign no produce nodos neutrales — todos los nodos
    quedan asignados a B1 o B2 según sgn(v_max[i]).
    Esto es una limitación respecto a PCD (Aronsson 2025).
    """
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {v: i for i, v in enumerate(nodes)}

    A = np.zeros((n, n))
    for u, v, d in G.edges(data=True):
        i, j = idx[u], idx[v]
        A[i, j] = d["sign"]
        A[j, i] = d["sign"]

    # Eigenvalor/vector dominante
    eigenvalues = np.linalg.eigvalsh(A)
    eigenvectors = np.linalg.eigh(A)[1]
    lambda_max = eigenvalues[-1]
    v_max = eigenvectors[:, -1]

    # Discretización: sgn(v_max[i])
    x_discrete = np.sign(v_max)
    x_discrete[x_discrete == 0] = 1   # desempate

    partition = {}
    for i, node in enumerate(nodes):
        partition[node] = 1 if x_discrete[i] > 0 else 2

    b1 = sum(1 for v in partition.values() if v == 1)
    b2 = sum(1 for v in partition.values() if v == 2)
    print(f"  EigenSign: B1={b1} nodos · B2={b2} nodos · λ_max={lambda_max:.4f}")

    return EigenSignResult(
        partition=partition,
        x=x_discrete,
        lambda_max=float(lambda_max),
        p_eig=float(lambda_max / n),
    )
