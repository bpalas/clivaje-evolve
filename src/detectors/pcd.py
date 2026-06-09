"""
detectors/pcd.py
================
Polarized Community Discovery — Aronsson & Chehreghani (2025).

Implementación con búsqueda local eficiente sobre matrices dispersas.
Función objetivo regularizada:
    f = (N_intra⁺ - N_intra⁻) + α(N_inter⁻ - N_inter⁺) - β·Σ|S_m|²

La versión sparse usa actualizaciones incrementales de la matriz M = 2·A·X,
lo que reduce la complejidad por iteración de O(n²) a O(nnz(A)).

Referencia: Aronsson & Chehreghani, "Polarized Community Discovery
in Signed Networks", NeurIPS 2025. arXiv:2502.02197
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.sparse import issparse, csr_matrix
from scipy.sparse.linalg import eigsh


# ---- Tipos de resultado ---------------------------------------------------- #

@dataclass
class PCDResult:
    """Resultado de la detección de comunidades polarizadas."""
    partition:  dict[str, int]   # nodo → bloque (1, 2, ..., k) | 0 = neutral
    x:          np.ndarray       # vector {-1, 0, +1}^n (B1→+1, B2→-1, N→0)
    nodes:      list[str]        # nodos en el mismo orden que x
    objective:  float            # valor de f al terminar
    n_iter:     int              # iteraciones hasta convergencia
    n_restarts: int              # reinicios realizados
    params:     dict = field(default_factory=dict)

    @property
    def block1(self) -> set[str]:
        return {n for n, l in self.partition.items() if l == 1}

    @property
    def block2(self) -> set[str]:
        return {n for n, l in self.partition.items() if l == 2}

    @property
    def neutrals(self) -> set[str]:
        return {n for n, l in self.partition.items() if l == 0}

    def summary(self) -> None:
        print(f"\n=== PCD Result ===")
        print(f"  Bloque 1  : {len(self.block1):4d} nodos")
        print(f"  Bloque 2  : {len(self.block2):4d} nodos")
        print(f"  Neutrales : {len(self.neutrals):4d} nodos")
        print(f"  Objetivo f: {self.objective:.4f}")
        print(f"  Converge  : iter {self.n_iter} (restart {self.n_restarts})")


# ---- Función principal ----------------------------------------------------- #

def run_pcd(
    A: np.ndarray | csr_matrix,
    nodes: list[str],
    k: int = 2,
    alpha: float = 1.0,
    beta: float = 0.01,
    n_restarts: int = 5,
    max_iter: int = 50,
    seed: int = 42,
) -> PCDResult:
    """
    Ejecuta PCD con búsqueda local eficiente (sparse-aware).

    Parameters
    ----------
    A : np.ndarray | csr_matrix
        Matriz de adyacencia signada (n × n), simétrica.
    nodes : list[str]
        Nombres de los nodos en el mismo orden que las filas de A.
    k : int
        Número de bloques polarizados (sin contar neutrales).
    alpha : float
        Peso del antagonismo inter-bloque. Default 1/(k-1) para k=2 → 1.0.
    beta : float
        Regularización por tamaño (penaliza asimetría).
        Aumentar → clusters más balanceados.
        Disminuir → más nodos neutrales.
    n_restarts : int
        Reinicios aleatorios; se retiene el mejor resultado.
    max_iter : int
        Máximo de iteraciones por reinicio.
    seed : int
        Semilla base para reproducibilidad.

    Returns
    -------
    PCDResult
    """
    # Asegurar formato sparse CSR para eficiencia
    if not issparse(A):
        A_s = csr_matrix(A)
    else:
        A_s = A.tocsr()

    n = len(nodes)
    rng = np.random.default_rng(seed)

    best_x = None
    best_obj = -np.inf
    best_iter = 0
    best_restart = 0

    for restart in range(n_restarts):
        x_int, obj, n_it = _local_search_sparse(
            A_s, n, k=k, alpha=alpha, beta=beta,
            max_iter=max_iter,
            rng=np.random.default_rng(rng.integers(0, 2**31))
        )
        if obj > best_obj:
            best_obj = obj
            best_x = x_int.copy()
            best_iter = n_it
            best_restart = restart

    # Mapear {0, 1, 2} → {0, +1, -1}
    x_final = np.zeros(n, dtype=int)
    x_final[best_x == 1] = +1
    x_final[best_x == 2] = -1

    partition = {nodes[i]: int(best_x[i]) for i in range(n)}

    return PCDResult(
        partition=partition,
        x=x_final,
        nodes=nodes,
        objective=best_obj,
        n_iter=best_iter,
        n_restarts=best_restart + 1,
        params=dict(k=k, alpha=alpha, beta=beta,
                    n_restarts=n_restarts, max_iter=max_iter),
    )


# ---- Motor de búsqueda local (sparse) -------------------------------------- #

def _local_search_sparse(
    A_s: csr_matrix,
    n: int,
    k: int,
    alpha: float,
    beta: float,
    max_iter: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, int]:
    """
    Búsqueda local con pre-cómputo incremental de M = 2·A·X.
    Complejidad por iteración: O(nnz(A)) en vez de O(n²).

    Ref: Algoritmo 3 de Aronsson & Chehreghani (2025).
    """
    # Inicialización aleatoria en {0, 1, 2}
    x = rng.integers(0, k + 1, size=n)   # 0=neutral, 1..k=bloques

    # Pre-cómputo de M (n × k): M[:,m] = 2 * A @ 1{x==m+1}
    X = np.zeros((n, k), dtype=float)
    for m in range(k):
        X[:, m] = (x == (m + 1)).astype(float)
    M = 2.0 * (A_s @ X)   # shape (n, k)

    obj = _compute_objective(A_s, x, k, alpha, beta)

    for it in range(max_iter):
        changed = False
        order = rng.permutation(n)

        for i in order:
            orig = x[i]

            # Gradiente G[c] para cada asignación c ∈ {0, 1, ..., k}
            eta_i = M[i].sum()
            G = np.zeros(k + 1)

            for m_idx in range(k):
                c = m_idx + 1
                is_in = 1 if orig == c else 0
                s_m = (x == c).sum()
                G[c] = (-beta
                        + (1 + alpha) * M[i, m_idx]
                        - 2 * beta * (s_m - is_in)
                        - alpha * eta_i)
            G[0] = 0.0   # neutral

            best_c = int(np.argmax(G))

            if best_c != orig:
                # Actualización incremental de M
                col_i = A_s[:, i].toarray().ravel() * 2.0
                if orig > 0:
                    M[:, orig - 1] -= col_i
                if best_c > 0:
                    M[:, best_c - 1] += col_i
                x[i] = best_c
                changed = True

        if not changed and it > 0:
            break

    obj = _compute_objective(A_s, x, k, alpha, beta)
    return x, obj, it + 1


def _compute_objective(
    A_s: csr_matrix,
    x: np.ndarray,
    k: int,
    alpha: float,
    beta: float,
) -> float:
    """
    f = (N_intra⁺ - N_intra⁻) + α(N_inter⁻ - N_inter⁺) - β·Σ|S_m|²
    Calculado eficientemente usando operaciones sparse.
    """
    from scipy.sparse import find as sp_find
    rows, cols, vals = sp_find(A_s)

    n_ip = n_in = n_ep = n_en = 0.0
    for i, j, v in zip(rows, cols, vals):
        if i >= j:
            continue
        xi, xj = x[i], x[j]
        if xi == 0 or xj == 0:
            continue
        if xi == xj:  # intra
            if v > 0: n_ip += v
            else:     n_in += abs(v)
        else:         # inter
            if v > 0: n_ep += v
            else:     n_en += abs(v)

    pol = (n_ip - n_in) + alpha * (n_en - n_ep)
    reg = beta * sum((x == m).sum() ** 2 for m in range(1, k + 1))
    return pol - reg


# ---- Utilidad: eigensign --------------------------------------------------- #

def run_eigensign(
    A: np.ndarray | csr_matrix,
    nodes: list[str],
    n_tau: int = 100,
    min_block_size: int = 5,
    seed: int = 42,
) -> PCDResult:
    """
    Variante espectral: asigna según eigenvector principal con umbral τ óptimo.
    Más rápido que la búsqueda local; útil como inicialización o benchmark.
    """
    if not issparse(A):
        A_s = csr_matrix(A)
    else:
        A_s = A.tocsr()

    n = len(nodes)

    # Eigenvector principal: 'LA' (mayor eigenvalor ALGEBRAICO) = eje de
    # polarización que maximiza x^T A x. No 'LM' (mayor magnitud), que con
    # |λ_min| > λ_max devolvería el modo heterofílico. Ver verify_eigenvector.py.
    try:
        _, vecs = eigsh(A_s.astype(float), k=1, which='LA',
                        v0=np.ones(n) / np.sqrt(n), tol=1e-3)
        v1 = vecs[:, 0]
    except Exception:
        vals, vecs = np.linalg.eigh(A_s.toarray())
        v1 = vecs[:, -1]

    # Normalizar
    v1 = v1 / (np.linalg.norm(v1) + 1e-12)
    abs_v1 = np.abs(v1)

    # Barrido de τ
    taus = np.linspace(0, abs_v1.max(), n_tau)
    best_x, best_pol, best_obj = None, -np.inf, -np.inf

    for tau in taus:
        x_try = np.zeros(n, dtype=int)
        mask = abs_v1 >= tau
        x_try[mask] = np.sign(v1[mask]).astype(int)

        # Fix: descartar particiones degeneradas (bloques demasiado pequeños)
        n_pos = int((x_try == 1).sum())
        n_neg = int((x_try == -1).sum())
        if n_pos < min_block_size or n_neg < min_block_size:
            continue

        pol = float(x_try @ (A_s @ x_try))
        denom = np.sum(x_try ** 2)
        pol = pol / denom if denom > 1e-9 else 0.0
        if pol > best_pol:
            best_pol = pol
            best_x = x_try.copy()

    # Convertir {-1,0,+1} → partición {0,1,2}
    part_int = np.zeros(n, dtype=int)
    part_int[best_x == 1] = 1
    part_int[best_x == -1] = 2

    partition = {nodes[i]: int(part_int[i]) for i in range(n)}

    return PCDResult(
        partition=partition,
        x=best_x,
        nodes=nodes,
        objective=best_pol,
        n_iter=1,
        n_restarts=1,
        params=dict(method="eigensign", n_tau=n_tau),
    )
