"""
metrics/structural.py
=====================
Métricas estructurales de la partición — dos familias complementarias:

  Familia A — Aronsson & Chehreghani (2025)
    Directamente comparables entre detectores (H01: benchmark PCD vs FAULTANA):
    POL   : polarización normalizada = [(N_ip - N_in) + α(N_en - N_ep)] / SIZE
    BAL   : balance de bloques = min(|S1|,|S2|) / max(|S1|,|S2|)
    SIZE  : número de nodos en bloques no-neutrales
    MAC   : mean anomaly count (densidad intra-bloque positiva)
    MAO   : mean anomaly outside (densidad inter-bloque negativa)
    CC+   : coherencia interna = (N_ip - N_in) / (N_ip + N_in)
    CC-   : coherencia externa = (N_en - N_ep) / (N_en + N_ep)
    DENS  : densidad de aristas entre bloques no-neutrales
    ISO   : fracción de aristas que involucran solo bloques no-neutrales

  Familia B — Fraxanet et al. (2024) / Bonchi et al. (2019)
    Interpretación por arista, sin depender del detector:
    antagonism  : fracción de aristas negativas entre bloques
    alignment   : fracción de aristas positivas dentro de bloques
    sai         : antagonism × alignment (Signed Alignment Index)
    frustration : fracción de aristas que contradicen la partición
    p_eig       : polarización espectral (λ_max de A / n)

Referencias:
  Aronsson & Chehreghani (2025), arXiv:2502.02197
  Fraxanet et al. (2024), PNAS Nexus
  Bonchi et al. (2019)
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import issparse, csr_matrix, find as sp_find
from scipy.sparse.linalg import eigsh


# ============================================================================ #
# FAMILIA A — Métricas Aronsson (comparación de detectores)                    #
# ============================================================================ #

def compute_aronsson_metrics(
    x: np.ndarray,
    A: np.ndarray | csr_matrix,
    alpha: float = 1.0,
    k: int = 2,
) -> dict:
    """
    Métricas del paper Aronsson & Chehreghani (2025), Apéndice B.3.

    Parameters
    ----------
    x : np.ndarray
        Vector de partición x ∈ {-1, 0, +1}^n.
        +1 → Bloque 1 (S1), -1 → Bloque 2 (S2), 0 → neutral.
    A : np.ndarray | csr_matrix
        Matriz de adyacencia signada (n × n), simétrica.
    alpha : float
        Peso del antagonismo (misma alpha usada en el detector).
    k : int
        Número de bloques (2 para bipartición estándar).

    Returns
    -------
    dict con claves: POL, BA_POL, SIZE, BAL, MAC, MAO, CC_pos, CC_neg, DENS, ISO
    """
    if not issparse(A):
        A_s = csr_matrix(A)
    else:
        A_s = A.tocsr()

    rows, cols, vals = sp_find(A_s)

    n_s1 = int((x == 1).sum())
    n_s2 = int((x == -1).sum())

    N_ip = N_in = N_ep = N_en = 0.0
    N_ip_s1 = N_ip_s2 = 0.0
    N_s0_inter = 0.0

    for i, j, v in zip(rows, cols, vals):
        if i >= j:
            continue
        xi, xj = x[i], x[j]

        if xi == xj and xi != 0:        # intra-bloque
            if v > 0:
                N_ip += v
                if xi == 1:  N_ip_s1 += v
                else:        N_ip_s2 += v
            else:
                N_in += abs(v)
        elif xi * xj < 0:               # inter-bloque (S1↔S2)
            if v > 0: N_ep += v
            else:     N_en += abs(v)
        elif (xi == 0) != (xj == 0):    # conexión bloque ↔ neutral
            N_s0_inter += abs(v)

    SIZE = n_s1 + n_s2
    BAL  = (min(n_s1, n_s2) / max(n_s1, n_s2)
            if max(n_s1, n_s2) > 0 else 0.0)

    denom_pol = SIZE if SIZE > 0 else 1.0
    POL    = ((N_ip - N_in) + alpha * (N_en - N_ep)) / denom_pol
    BA_POL = POL * BAL

    CC_pos = ((N_ip - N_in) / (N_ip + N_in)
              if (N_ip + N_in) > 0 else 0.0)
    CC_neg = ((N_en - N_ep) / (N_en + N_ep)
              if (N_en + N_ep) > 0 else 0.0)

    den_mac_s1 = n_s1 * (n_s1 - 1)
    den_mac_s2 = n_s2 * (n_s2 - 1)
    mac_s1 = N_ip_s1 / den_mac_s1 if den_mac_s1 > 0 else 0.0
    mac_s2 = N_ip_s2 / den_mac_s2 if den_mac_s2 > 0 else 0.0
    MAC = (mac_s1 + mac_s2) / k if k > 0 else 0.0

    den_mao = n_s1 * n_s2
    MAO = N_en / den_mao if den_mao > 0 else 0.0

    N_nz     = N_ip + N_in + N_ep + N_en
    den_dens = SIZE * (SIZE - 1)
    DENS = N_nz / den_dens if den_dens > 0 else 0.0

    den_iso = N_nz + N_s0_inter
    ISO = N_nz / den_iso if den_iso > 0 else 0.0

    return {
        "POL":    round(POL, 4),
        "BA_POL": round(BA_POL, 4),
        "SIZE":   SIZE,
        "BAL":    round(BAL, 4),
        "MAC":    round(MAC, 4),
        "MAO":    round(MAO, 4),
        "CC_pos": round(CC_pos, 4),
        "CC_neg": round(CC_neg, 4),
        "DENS":   round(DENS, 4),
        "ISO":    round(ISO, 4),
        # Conteos crudos para debug
        "N_intra_pos": round(N_ip, 2),
        "N_intra_neg": round(N_in, 2),
        "N_inter_pos": round(N_ep, 2),
        "N_inter_neg": round(N_en, 2),
        "n_S1":  n_s1,
        "n_S2":  n_s2,
        "n_neutral": int((x == 0).sum()),
    }


# ============================================================================ #
# FAMILIA B — Métricas Fraxanet/Bonchi (interpretación por arista)             #
# ============================================================================ #

def compute_structural_metrics(
    x: np.ndarray,
    A: np.ndarray | csr_matrix,
) -> dict:
    """
    Métricas de estructura de signo: antagonism, alignment, SAI, frustration,
    y polarización espectral p_eig.
    """
    if not issparse(A):
        A_s = csr_matrix(A)
    else:
        A_s = A.tocsr()

    rows, cols, vals = sp_find(A_s)

    n_ip = n_in = n_ep = n_en = n_neutral_edge = 0

    for i, j, v in zip(rows, cols, vals):
        if i >= j:
            continue
        xi, xj = x[i], x[j]

        if xi == 0 or xj == 0:
            n_neutral_edge += 1
            continue
        if xi == xj:
            if v > 0: n_ip += 1
            else:     n_in += 1
        else:
            if v > 0: n_ep += 1
            else:     n_en += 1

    inter_total = n_ep + n_en
    intra_total = n_ip + n_in
    total       = intra_total + inter_total

    antagonism  = n_en / inter_total if inter_total > 0 else 0.0
    alignment   = n_ip / intra_total if intra_total > 0 else 0.0
    sai         = antagonism * alignment
    frustration = (n_in + n_ep) / total if total > 0 else 0.0

    # Polarización espectral (λ_max / n): 'LA' = mayor eigenvalor ALGEBRAICO
    # (el eje de polarización), no 'LM' (mayor magnitud).
    n = A_s.shape[0]
    try:
        vals_eig, _ = eigsh(A_s.astype(float), k=1, which='LA',
                            v0=np.ones(n) / np.sqrt(n), tol=1e-3)
        lambda_max = float(vals_eig[-1])
    except Exception:
        lambda_max = float(np.linalg.eigvalsh(A_s.toarray())[-1])

    p_eig = lambda_max / n if n > 0 else 0.0

    return {
        "antagonism":     round(antagonism, 4),
        "alignment":      round(alignment, 4),
        "sai":            round(sai, 4),
        "frustration":    round(frustration, 4),
        "p_eig":          round(p_eig, 4),
        "lambda_max":     round(lambda_max, 4),
        "n_intra_pos":    n_ip,
        "n_intra_neg":    n_in,
        "n_inter_pos":    n_ep,
        "n_inter_neg":    n_en,
        "n_neutral_edges": n_neutral_edge,
    }


# ============================================================================ #
# Métricas de comparación entre detectores (H01)                               #
# ============================================================================ #

def compare_partitions(
    x_a: np.ndarray,
    x_b: np.ndarray,
    nodes: list[str] | None = None,
) -> dict:
    """
    Compara dos particiones sobre los mismos nodos.
    Métricas: NMI, ARI, concordancia de membresía.

    Returns
    -------
    dict con: NMI, ARI, pct_agreement
    """
    from sklearn.metrics import (
        normalized_mutual_info_score,
        adjusted_rand_score,
    )

    # Alinear etiquetas antes de comparar (resolver label switching)
    x_a_aligned, x_b_aligned = _align_labels(x_a, x_b)

    nmi = normalized_mutual_info_score(x_a_aligned, x_b_aligned,
                                       average_method="arithmetic")
    ari = adjusted_rand_score(x_a_aligned, x_b_aligned)
    agreement = (x_a_aligned == x_b_aligned).mean()

    return {
        "NMI":         round(float(nmi), 4),
        "ARI":         round(float(ari), 4),
        "pct_agreement": round(float(agreement), 4),
    }


def _align_labels(
    x_a: np.ndarray,
    x_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Alinea las etiquetas de x_b para que correspondan lo mejor posible
    con las de x_a (resuelve el problema de label switching).
    Solo relevante cuando los detectores usan convenciones distintas
    para B1 y B2.
    """
    # Probar las dos permutaciones posibles (B1↔B2) y elegir la de mayor acuerdo
    x_b_flipped = -x_b   # intercambia +1 y -1, deja 0 intacto
    agree_orig  = (x_a == x_b).mean()
    agree_flip  = (x_a == x_b_flipped).mean()
    if agree_flip > agree_orig:
        return x_a.copy(), x_b_flipped.copy()
    return x_a.copy(), x_b.copy()
