"""
metrics/temporal.py
===================
Estabilidad estructural temporal — H04.

Métrica principal: correlación del eigenvector dominante de la matriz de
adyacencia signada A (el que maximiza x^T A x — EigenSign, Bonchi 2019)
entre snapshots consecutivos. A diferencia del Jaccard de membresía, esta
métrica es invariante a la rotación composicional de actores (el cast
de actores puede cambiar sin que la correlación caiga artificialmente).

NOTA: pese al nombre histórico "L^±" en versiones previas, esta métrica
opera sobre la adyacencia A, no sobre la Laplaciana D-A.

También incluye: detección de punto de inflexión (oct 2019 — estallido social)
y test de Mann-Whitney antes/después.

Referencias:
  Fontan et al. (2024): eigenvalores L^± ↔ dimensionalidad del conflicto.
  Cucuringu et al. (2019): SPONGE — clustering espectral de redes signadas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import issparse, csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import pearsonr, mannwhitneyu
from dataclasses import dataclass


# ---- Tipos de resultado ---------------------------------------------------- #

@dataclass
class TemporalStabilityResult:
    """Resultado del análisis de estabilidad temporal."""
    periods:      list[str]       # etiquetas de los periodos
    correlations: list[float]     # r(t, t+1) entre eigenvectores consecutivos
    breakpoint:   str | None      # periodo de mayor caída (si hay)
    mw_statistic: float | None    # Mann-Whitney U (pre vs post estallido)
    mw_pvalue:    float | None

    def summary(self) -> None:
        print("\n=== Estabilidad temporal (eigenvector dominante de A) ===")
        print(f"  {'Periodo':<12}  {'Periodo+1':<12}  {'r':>6}")
        for i, (p, r) in enumerate(zip(self.periods[:-1], self.correlations)):
            print(f"  {p:<12}  {self.periods[i+1]:<12}  {r:>6.3f}")
        print(f"\n  Media : {np.mean(self.correlations):.3f}")
        print(f"  Mínimo: {min(self.correlations):.3f}  ({self.periods[np.argmin(self.correlations)]})")
        if self.breakpoint:
            print(f"  Punto de inflexión detectado: {self.breakpoint}")
        if self.mw_pvalue is not None:
            print(f"\n  Mann-Whitney (pre vs post estallido):")
            print(f"    U = {self.mw_statistic:.1f}, p = {self.mw_pvalue:.4f}")
            sig = "SIGNIFICATIVO" if self.mw_pvalue < 0.05 else "no significativo"
            print(f"    -> {sig} (alpha=0.05)")


# ---- Función principal ----------------------------------------------------- #

def compute_temporal_stability(
    snapshots: dict[str, tuple],
    breakpoint_period: str = "2019-H2",
) -> TemporalStabilityResult:
    """
    Calcula la correlación del eigenvector dominante de la adyacencia
    signada A entre snapshots semestrales consecutivos, alineando por
    nombre de nodo.

    Parameters
    ----------
    snapshots : dict[str, tuple(A, nodes)]
        Diccionario {'2014-H1': (A_t, nodes_t), ...}
        A_t : matriz de adyacencia signada (scipy CSR o numpy)
        nodes_t : list[str] — nombres de nodos en el mismo orden que A_t
    breakpoint_period : str
        Periodo de quiebre estructural (estallido = '2019-H2').

    Returns
    -------
    TemporalStabilityResult
    """
    periods = sorted(snapshots.keys())
    n_per   = len(periods)

    if n_per < 2:
        raise ValueError("Se necesitan al menos 2 periodos para calcular estabilidad.")

    correlations = []

    for i in range(n_per - 1):
        p_t  = periods[i]
        p_t1 = periods[i + 1]

        A_t,  nodes_t  = snapshots[p_t]
        A_t1, nodes_t1 = snapshots[p_t1]

        r = _eigvec_correlation(A_t, nodes_t, A_t1, nodes_t1)
        correlations.append(r)

    # Punto de inflexión: periodo con mayor caída en correlación
    drops = [correlations[i] - correlations[i + 1]
             for i in range(len(correlations) - 1)]
    breakpoint = None
    if drops:
        idx_break = int(np.argmax(drops))
        breakpoint = periods[idx_break + 1]

    # Mann-Whitney pre/post estallido
    mw_stat = mw_pval = None
    if breakpoint_period in periods:
        bp_idx = periods.index(breakpoint_period)
        pre_correlations  = correlations[:bp_idx]
        post_correlations = correlations[bp_idx:]
        if pre_correlations and post_correlations:
            # Test: r_post > r_pre? (H4: estallido consolido, no rompio el eje)
            # alternative="less" = H1: mediana(pre) < mediana(post)
            stat, pval = mannwhitneyu(
                pre_correlations, post_correlations, alternative="less"
            )
            mw_stat = float(stat)
            mw_pval = float(pval)

    return TemporalStabilityResult(
        periods=periods,
        correlations=correlations,
        breakpoint=breakpoint,
        mw_statistic=mw_stat,
        mw_pvalue=mw_pval,
    )


# ---- Utilidades ------------------------------------------------------------ #

def _eigvec_correlation(
    A_t:     np.ndarray | csr_matrix,
    nodes_t: list[str],
    A_t1:    np.ndarray | csr_matrix,
    nodes_t1: list[str],
) -> float:
    """
    Correlación de Pearson entre eigenvectores dominantes de dos matrices,
    alineada por nombre de nodo (intersección de nodos comunes).

    Sin esta alineación, el índice 0 en t puede ser un actor distinto
    al índice 0 en t+1, produciendo correlaciones espurias cercanas a 0.
    """
    u_t  = _principal_eigvec(A_t)
    u_t1 = _principal_eigvec(A_t1)

    # Intersección de nodos presentes en ambos periodos
    set_t  = {n: i for i, n in enumerate(nodes_t)}
    set_t1 = {n: i for i, n in enumerate(nodes_t1)}
    common = sorted(set(set_t) & set(set_t1))

    if len(common) < 5:
        return 0.0  # muy pocos nodos comunes — correlación no confiable

    idx_t  = [set_t[n]  for n in common]
    idx_t1 = [set_t1[n] for n in common]

    v_t  = u_t[idx_t]
    v_t1 = u_t1[idx_t1]

    if np.std(v_t) < 1e-10 or np.std(v_t1) < 1e-10:
        return 0.0

    r, _ = pearsonr(v_t, v_t1)
    # El eigenvector es único salvo signo (v y -v son igual de válidos).
    # Tomar abs(r) resuelve la ambigüedad de signo entre periodos.
    return float(abs(r))


def _principal_eigvec(A: np.ndarray | csr_matrix) -> np.ndarray:
    """Calcula el eigenvector principal (mayor eigenvalor) de A."""
    if not issparse(A):
        A_s = csr_matrix(A)
    else:
        A_s = A.tocsr()

    n = A_s.shape[0]
    if n < 2:
        return np.zeros(n)

    try:
        # 'LA' (mayor eigenvalor ALGEBRAICO) = eje de polarización que maximiza
        # x^T A x. NO 'LM' (mayor magnitud): si |λ_min| > λ_max, 'LM' devuelve
        # el modo heterofílico (λ_min), no el clivaje. Ver scripts/verify_eigenvector.py.
        _, vecs = eigsh(A_s.astype(float), k=1, which='LA',
                        v0=np.ones(n) / np.sqrt(n), tol=1e-3, maxiter=500)
        v = vecs[:, 0]
    except Exception:
        vals, vecs = np.linalg.eigh(A_s.toarray())
        v = vecs[:, -1]   # mayor eigenvalor algebraico (denso, exacto)

    return v / (np.linalg.norm(v) + 1e-12)


def compute_d_eff(A: np.ndarray | csr_matrix) -> float:
    """
    Dimensionalidad efectiva del espectro de la adyacencia signada A
    (Fontan et al. 2024).

    D_eff = exp(-Σ w_m · log(w_m))
    donde w_m = |λ_m| / Σ|λ_k| son los pesos normalizados de los eigenvalores.

    D_eff ≈ 1 → un solo eje de conflicto dominante.
    D_eff ≈ k → k dimensiones de conflicto independientes.
    """
    if not issparse(A):
        A_s = csr_matrix(A)
    else:
        A_s = A.tocsr()

    n = A_s.shape[0]
    if n < 2:
        return 1.0

    try:
        lambdas = np.linalg.eigvalsh(A_s.toarray())
    except Exception:
        return float("nan")

    abs_l = np.abs(lambdas)
    total = abs_l.sum()
    if total < 1e-12:
        return 1.0

    w = abs_l / total
    w = w[w > 1e-12]   # evitar log(0)
    d_eff = float(np.exp(-np.sum(w * np.log(w))))
    return round(d_eff, 4)
