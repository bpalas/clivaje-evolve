"""
graph/builder.py
================
Construye redes signadas ponderadas desde la tabla de aristas.

Tres tipos de redes:
  - G_total    : toda la red, todos los temas
  - G_topic    : subgrafo por tema τ (política, economía, ...)
  - G_snapshot : subgrafo por ventana temporal t (semestral por defecto)
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import Literal


SignRule = Literal["sum", "majority", "weighted"]


# ---- Función principal ---------------------------------------------------- #

def build_signed_graph(
    df: pd.DataFrame,
    sign_rule: SignRule = "majority",
    k_min: int = 5,
    self_loops: bool = False,
) -> nx.Graph:
    """
    Construye un grafo signado no dirigido desde la tabla de aristas.

    Parameters
    ----------
    df : pd.DataFrame
        Tabla de aristas con columnas actor_1, actor_2, sign.
    sign_rule : {'sum', 'majority', 'weighted'}
        Regla para agregar múltiples aristas entre el mismo par:
        - 'sum'      : suma de signos → positivo si > 0, negativo si < 0
        - 'majority' : signo dominante si > 60% son del mismo tipo
        - 'weighted' : promedio ponderado (devuelve float en [-1, 1])
    k_min : int
        Mínimo de aristas entre un par para incluirlo en la red.
    self_loops : bool
        Si False (default), descarta aristas donde actor_1 == actor_2.

    Returns
    -------
    nx.Graph
        Grafo con atributo 'sign' en cada arista (+1 o -1) y
        'weight' (número de aristas originales que lo respaldan).
    """
    if not self_loops:
        df = df[df["actor_1"] != df["actor_2"]].copy()

    # Normalizar dirección del par (siempre a1 < a2 lexicográficamente)
    mask = df["actor_1"] > df["actor_2"]
    df.loc[mask, ["actor_1", "actor_2"]] = df.loc[mask, ["actor_2", "actor_1"]].values

    # Agrupar por par
    grouped = df.groupby(["actor_1", "actor_2"])

    G = nx.Graph()
    included = 0

    for (a1, a2), group in grouped:
        n = len(group)
        if n < k_min:
            continue

        sign = _aggregate_sign(group["sign"].values, rule=sign_rule)
        if sign == 0:
            continue   # par ambiguo — descartar

        G.add_edge(a1, a2, sign=sign, weight=n)
        included += 1

    print(f"[OK] Red construida: {G.number_of_nodes()} nodos · "
          f"{G.number_of_edges()} aristas · "
          f"{included} pares incluidos (k_min={k_min}, rule={sign_rule})")

    pos_edges = sum(1 for _, _, d in G.edges(data=True) if d["sign"] == 1)
    neg_edges = G.number_of_edges() - pos_edges
    print(f"     Aristas positivas: {pos_edges} · negativas: {neg_edges} · "
          f"frustración teórica mínima: {neg_edges / max(G.number_of_edges(), 1):.2%}")

    return G


def build_topic_graphs(
    df: pd.DataFrame,
    topics: list[str] = None,
    **kwargs,
) -> dict[str, nx.Graph]:
    """
    Construye un subgrafo por tema.

    Returns
    -------
    dict[str, nx.Graph]
        {'politica': G_pol, 'economia': G_eco, ...}
    """
    if topics is None:
        topics = df["topic"].unique().tolist()

    graphs = {}
    for topic in topics:
        sub = df[df["topic"] == topic]
        if len(sub) == 0:
            continue
        print(f"\n[tema={topic}]", end=" ")
        graphs[topic] = build_signed_graph(sub, **kwargs)

    return graphs


def build_snapshots(
    df: pd.DataFrame,
    window: Literal["semester", "annual"] = "semester",
    **kwargs,
) -> dict[str, nx.Graph]:
    """
    Construye subgrafos por ventana temporal.

    Returns
    -------
    dict[str, nx.Graph]
        {'2014-H1': G_t, '2014-H2': G_t, ...}
    """
    df = df.copy()
    df["year"] = df["date"].dt.year

    if window == "semester":
        df["period"] = df["year"].astype(str) + "-H" + df["date"].dt.month.apply(
            lambda m: "1" if m <= 6 else "2"
        )
    else:
        df["period"] = df["year"].astype(str)

    snapshots = {}
    for period in sorted(df["period"].unique()):
        sub = df[df["period"] == period]
        print(f"\n[snapshot={period}]", end=" ")
        snapshots[period] = build_signed_graph(sub, **kwargs)

    return snapshots


def adjacency_matrix(G: nx.Graph) -> tuple[np.ndarray, list]:
    """
    Devuelve la matriz de adyacencia signada densa y la lista de nodos.
    Usar para operaciones que requieren numpy (null model p(i), D_eff).

    Returns
    -------
    A : np.ndarray  (float64, densa)
    nodes : list
    """
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {v: i for i, v in enumerate(nodes)}

    A = np.zeros((n, n), dtype=float)
    for u, v, d in G.edges(data=True):
        i, j = idx[u], idx[v]
        A[i, j] = d["sign"]
        A[j, i] = d["sign"]

    return A, nodes


def sparse_adjacency_matrix(G: nx.Graph):
    """
    Devuelve la matriz de adyacencia signada en formato scipy CSR y la lista de nodos.
    Usar para PCD y operaciones espectrales (eigenvectores, D_eff sobre redes grandes).

    Returns
    -------
    A_s : scipy.sparse.csr_matrix
    nodes : list
    """
    from scipy.sparse import csr_matrix

    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return csr_matrix((0, 0), dtype=float), nodes

    idx = {v: i for i, v in enumerate(nodes)}

    rows, cols, data = [], [], []
    for u, v, d in G.edges(data=True):
        i, j = idx[u], idx[v]
        s = float(d["sign"])
        rows += [i, j]
        cols += [j, i]
        data += [s, s]

    A_s = csr_matrix((data, (rows, cols)), shape=(n, n), dtype=float)
    A_s.sum_duplicates()
    A_s.eliminate_zeros()
    return A_s, nodes


# ---- Helpers internos ----------------------------------------------------- #

def _aggregate_sign(signs: np.ndarray, rule: SignRule) -> int:
    if rule == "sum":
        s = int(np.sign(signs.sum()))
        return s

    elif rule == "majority":
        pos = (signs == 1).sum()
        neg = (signs == -1).sum()
        total = len(signs)
        if pos / total > 0.6:
            return 1
        elif neg / total > 0.6:
            return -1
        return 0   # ambiguo

    elif rule == "weighted":
        mean = signs.mean()
        if mean > 0.1:
            return 1
        elif mean < -0.1:
            return -1
        return 0

    raise ValueError(f"sign_rule desconocida: {rule}")
