"""
metrics/alignment.py
====================
Métricas de alineación temática — H02.

  D_eff   : número efectivo de dimensiones del espectro de la adyacencia
             signada A (Fontan et al., 2024)
  Align_T : índice de alineación temática entre el eje de clivaje global
             y los conflictos de cada (macro)tema.

La hipótesis H02 es: Align_T_observado >> E[Align_T_null]
donde Align_T_null viene del null model de permutación de signos.

------------------------------------------------------------------------------
DOS DEFINICIONES DE Align_T — leer antes de usar
------------------------------------------------------------------------------
1. CANÓNICA (fracción de aristas) — `compute_align_T_edges` y siguientes.
   Es la definición de la tesis (Cap. 5) y la que generó los resultados
   reportados (stage3_H02b_align_t_v2.csv, Align_T global = 0.682):

       Align_T(τ) = (N⁺_intra + N⁻_inter) / |E(G_τ)|

   medida respecto a la bipartición GLOBAL x (PCD sobre la red completa).
   El global es el promedio simple de los Align_T temáticos. USAR ESTA.

2. OBSOLETA (correlación de eigenvectores) — `compute_align_T`,
   `null_model_align_T`, `_dominant_eigenvector`. Versión previa que
   correlacionaba eigenvectores de Laplacianos por tema. NO es la métrica
   de la tesis y quedó sin resultado (stage3_H02b_align_t.csv vacío).
   Conservada solo por trazabilidad histórica. NO USAR.
------------------------------------------------------------------------------
"""

import numpy as np
import networkx as nx
from scipy.linalg import eigh
from scipy.stats import pearsonr


# ---- D_eff ---------------------------------------------------------------- #

def compute_d_eff(A: np.ndarray) -> float:
    """
    Número efectivo de dimensiones de conflicto.

    D_eff = exp(-Σ w_k · log(w_k))   con w_k = |λ_k| / Σ|λ_j|

    D_eff ≈ 1 → un solo eje dominante (clivaje fuerte)
    D_eff >> 1 → múltiples conflictos independientes

    Reference: Fontan et al. (2024), "Populations of signed networks".

    Parameters
    ----------
    A : np.ndarray
        Matriz de adyacencia signada.

    Returns
    -------
    float
        D_eff ∈ [1, n]
    """
    eigenvalues = np.linalg.eigvalsh(A)
    weights = np.abs(eigenvalues)
    total = weights.sum()
    if total == 0:
        return 1.0

    weights = weights / total
    # Filtrar ceros para evitar log(0)
    weights = weights[weights > 1e-10]
    d_eff = np.exp(-np.sum(weights * np.log(weights)))
    return float(d_eff)


# ---- Align_T -------------------------------------------------------------- #

def compute_align_T(
    G_political: nx.Graph,
    topic_graphs: dict[str, nx.Graph],
    common_nodes: list[str] = None,
) -> dict:
    """
    [DEPRECATED — versión obsoleta por correlación de eigenvectores.
     Usar compute_align_T_edges (fracción de aristas). Ver docstring del módulo.]

    Calcula el índice de alineación temática Align_T.

    Align_T = Σ_τ weight_τ · |corr(v_pol, v_τ)|

    donde v_pol y v_τ son los eigenvectores dominantes de los
    Laplacianos signados de la red política y de cada red temática,
    y weight_τ es proporcional al volumen (número de aristas) del tema τ.

    Parameters
    ----------
    G_political : nx.Graph
        Subgrafo del tema 'política'.
    topic_graphs : dict[str, nx.Graph]
        Subgrafos de los demás temas {'economia': G_eco, ...}.
    common_nodes : list[str], optional
        Si se provee, restringe el análisis a estos nodos.

    Returns
    -------
    dict con:
        align_T     : float — índice global
        per_topic   : dict — alineación por tema
        weights     : dict — pesos por tema (fracción de aristas)
    """
    # Eigenvector dominante de la red política
    v_pol, pol_nodes = _dominant_eigenvector(G_political)

    if v_pol is None:
        return {"align_T": None, "per_topic": {}, "weights": {}}

    per_topic = {}
    weights = {}
    total_edges = sum(G.number_of_edges() for G in topic_graphs.values())

    for topic, G_topic in topic_graphs.items():
        if G_topic.number_of_edges() == 0:
            continue

        v_topic, topic_nodes = _dominant_eigenvector(G_topic)
        if v_topic is None:
            continue

        # Alinear en el subconjunto de nodos comunes
        shared = list(set(pol_nodes) & set(topic_nodes))
        if len(shared) < 5:   # mínimo de nodos para correlación
            continue

        pol_idx = [pol_nodes.index(n) for n in shared]
        top_idx = [topic_nodes.index(n) for n in shared]

        v_pol_shared = v_pol[pol_idx]
        v_top_shared = v_topic[top_idx]

        corr, _ = pearsonr(v_pol_shared, v_top_shared)
        per_topic[topic] = abs(corr)
        weights[topic] = G_topic.number_of_edges() / max(total_edges, 1)

    if not per_topic:
        return {"align_T": None, "per_topic": per_topic, "weights": weights}

    # Promedio ponderado
    align_T = sum(per_topic[t] * weights[t] for t in per_topic) / sum(weights.values())

    return {
        "align_T": align_T,
        "per_topic": per_topic,
        "weights": weights,
    }


def null_model_align_T(
    G_total: nx.Graph,
    G_political: nx.Graph,
    topic_graphs: dict[str, nx.Graph],
    n_perm: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Null model para H02: distribución de Align_T bajo permutación de signos.

    Returns
    -------
    dict con:
        observed     : float — Align_T observado
        null_mean    : float — media del null model
        null_std     : float — desviación estándar del null model
        p_value      : float — fracción de permutaciones ≥ observado
        null_dist    : np.ndarray — distribución completa
    """
    rng = np.random.default_rng(seed)

    # Valor observado
    obs = compute_align_T(G_political, topic_graphs)
    observed = obs.get("align_T")

    if observed is None:
        return {"observed": None, "p_value": None}

    null_values = []
    for _ in range(n_perm):
        # Permutar signos en G_total, reconstruir subgrafos temáticos
        G_perm = _permute_graph_signs(G_total, rng)

        # Reconstruir subgrafos temáticos con los signos permutados
        # (conservar estructura de aristas, cambiar signos)
        topic_perm = {}
        for topic, G_t in topic_graphs.items():
            G_tp = _subgraph_with_permuted_signs(G_t, G_perm)
            topic_perm[topic] = G_tp

        G_pol_perm = _subgraph_with_permuted_signs(G_political, G_perm)

        result = compute_align_T(G_pol_perm, topic_perm)
        if result.get("align_T") is not None:
            null_values.append(result["align_T"])

    null_arr = np.array(null_values)
    p_value = (null_arr >= observed).mean() if len(null_arr) > 0 else None

    return {
        "observed": observed,
        "null_mean": null_arr.mean(),
        "null_std": null_arr.std(),
        "p_value": p_value,
        "null_dist": null_arr,
        "h02_confirmed": p_value is not None and p_value < 0.05,
    }


# ============================================================================ #
# VERSIÓN CANÓNICA — Align_T por fracción de aristas (la usada en la tesis)     #
# ============================================================================ #

def compute_align_T_edges(G_topic: nx.Graph, partition_global: dict) -> dict:
    """
    Align_T de un (macro)tema: fracción de aristas del subgrafo temático
    que respetan la bipartición GLOBAL (positivas intra-bloque o negativas
    inter-bloque).

        Align_T(τ) = (N⁺_intra + N⁻_inter) / |E(G_τ)|

    Definición de la tesis (Cap. 5). Las aristas con algún extremo neutral
    (bloque 0) en la partición global se excluyen.

    Parameters
    ----------
    G_topic : nx.Graph
        Subgrafo del tema, con atributo 'sign' (+1/-1) en cada arista.
    partition_global : dict[str, int]
        Bipartición global {nodo: +1 | -1 | 0} (de PCD sobre la red completa).

    Returns
    -------
    dict con: align_T, n_intra, n_inter, n_total, cc_neg_inter
              (align_T = None si no hay aristas no-neutrales).
    """
    n_intra = n_inter = n_aligned = n_inter_neg = 0
    for u, v, d in G_topic.edges(data=True):
        bu = partition_global.get(u, 0)
        bv = partition_global.get(v, 0)
        if bu == 0 or bv == 0:
            continue
        s = d["sign"]
        if bu == bv:                  # intra-bloque
            n_intra += 1
            if s > 0:
                n_aligned += 1        # positiva intra → alineada con el clivaje
        else:                         # inter-bloque
            n_inter += 1
            if s < 0:
                n_aligned += 1        # negativa inter → alineada con el clivaje
                n_inter_neg += 1
    n_total = n_intra + n_inter
    return {
        "align_T":      n_aligned / n_total if n_total else None,
        "n_intra":      n_intra,
        "n_inter":      n_inter,
        "n_total":      n_total,
        "cc_neg_inter": n_inter_neg / n_inter if n_inter else 0.0,
    }


def align_T_global_edges(topic_graphs: dict, partition_global: dict) -> dict:
    """
    Align_T por tema + global. El global es el PROMEDIO SIMPLE de los Align_T
    temáticos (consistente con el 0.682 reportado en la tesis: media de los
    16 macro-temas).

    Returns
    -------
    dict con: per_topic (dict tema→align_T), align_T_global (float|None),
              detail (dict tema→métricas completas).
    """
    per_topic, detail = {}, {}
    for topic, G_t in topic_graphs.items():
        r = compute_align_T_edges(G_t, partition_global)
        if r["align_T"] is None:
            continue
        per_topic[topic] = r["align_T"]
        detail[topic] = r
    align_global = float(np.mean(list(per_topic.values()))) if per_topic else None
    return {"per_topic": per_topic, "align_T_global": align_global, "detail": detail}


def null_model_align_T_edges(
    topic_graphs: dict,
    partition_global: dict,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Null model para H02 (versión canónica): distribución del Align_T global
    bajo permutación de signos, preservando topología y partición global.
    Bajo el nulo, Align_T → ~0.5 (aristas alineadas por azar).

    Returns
    -------
    dict con: observed, null_mean, null_std, p_value, null_dist, h02_confirmed.
    """
    rng = np.random.default_rng(seed)
    obs = align_T_global_edges(topic_graphs, partition_global)["align_T_global"]
    if obs is None:
        return {"observed": None, "p_value": None}

    null_vals = []
    for _ in range(n_perm):
        perm_graphs = {t: _permute_graph_signs(G, rng)
                       for t, G in topic_graphs.items()}
        a = align_T_global_edges(perm_graphs, partition_global)["align_T_global"]
        if a is not None:
            null_vals.append(a)

    null_arr = np.array(null_vals)
    p_value = float((null_arr >= obs).mean()) if len(null_arr) else None
    return {
        "observed":  obs,
        "null_mean": float(null_arr.mean()) if len(null_arr) else None,
        "null_std":  float(null_arr.std()) if len(null_arr) else None,
        "p_value":   p_value,
        "null_dist": null_arr,
        "h02_confirmed": p_value is not None and p_value < 0.05,
    }


# ---- Helpers -------------------------------------------------------------- #

def _dominant_eigenvector(G: nx.Graph) -> tuple[np.ndarray | None, list]:
    """
    [OBSOLETO — solo lo usa la versión deprecada compute_align_T.]

    Devuelve el eigenvector del eigenvalor MÁXIMO del Laplaciano signado
    L = D - A. ADVERTENCIA: para L = D - A (PSD), el eigenvalor máximo
    corresponde al modo de MÁXIMA frustración, no al eje de clivaje (que
    está en el eigenvalor mínimo, o en el eigenvalor máximo de A). Esta es
    una de las razones por las que esta versión fue reemplazada por
    compute_align_T_edges.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n < 3:
        return None, nodes

    idx = {v: i for i, v in enumerate(nodes)}
    A = np.zeros((n, n))
    for u, v, d in G.edges(data=True):
        i, j = idx[u], idx[v]
        A[i, j] = d["sign"]
        A[j, i] = d["sign"]

    # Laplaciano signado: L^± = D - A donde D_ii = Σ_j |A_ij|
    D = np.diag(np.abs(A).sum(axis=1))
    L = D - A

    try:
        # Eigenvalores de L (simétrica → usar eigh para eficiencia)
        eigenvalues, eigenvectors = eigh(L)
        # Tomar el eigenvector del eigenvalor MÁXIMO
        v_max = eigenvectors[:, -1]
        return v_max, nodes
    except Exception:
        return None, nodes


def _permute_graph_signs(G: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Crea copia de G con signos permutados aleatoriamente."""
    G_perm = G.copy()
    edges = list(G_perm.edges(data=True))
    signs = np.array([d["sign"] for _, _, d in edges])
    perm_signs = signs[rng.permutation(len(signs))]
    for (u, v, _), new_sign in zip(edges, perm_signs):
        G_perm[u][v]["sign"] = new_sign
    return G_perm


def _subgraph_with_permuted_signs(G_sub: nx.Graph, G_perm: nx.Graph) -> nx.Graph:
    """Crea subgrafo con los mismos nodos/aristas de G_sub pero signos de G_perm."""
    G_new = nx.Graph()
    G_new.add_nodes_from(G_sub.nodes())
    for u, v in G_sub.edges():
        if G_perm.has_edge(u, v):
            sign = G_perm[u][v]["sign"]
        else:
            sign = G_sub[u][v]["sign"]   # fallback al original
        G_new.add_edge(u, v, sign=sign, weight=G_sub[u][v].get("weight", 1))
    return G_new
