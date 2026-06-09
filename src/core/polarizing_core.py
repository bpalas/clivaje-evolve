"""
core/polarizing_core.py
=======================
Núcleo polarizante — H03.

Calcula el score individual p(i) = x_i · (Ax)_i para cada nodo,
estima el umbral τ = μ₀ + k·σ₀ desde un null model de permutación
de signos, y clasifica cada nodo en la taxonomía de 4 roles.

Referencias:
  - Bonchi et al. (2019): framework x^T A x
  - Gallo et al. (2024): frustración local por nodo
  - Borgatti & Everett (2000): core-periphery
  - Gullo et al. (2026): densest polarized subgraph
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum


class Role(str, Enum):
    CORE        = "nucleo_polarizante"    # p(i) >> null, baja frustración
    PERIPHERY   = "periferia_alineada"    # p(i) bajo-medio, baja frustración
    DISSIDENT   = "disidente_latente"     # alta frustración (cruces de bloque)
    NEUTRAL     = "neutral_estructural"   # fuera del eje de conflicto


@dataclass
class CoreResult:
    """Resultado del análisis de núcleo polarizante."""
    roles: dict[str, Role]          # nodo → rol
    p_obs: np.ndarray               # score observado por nodo
    p_null_mean: np.ndarray         # μ₀ del null model
    p_null_std: np.ndarray          # σ₀ del null model
    tau: np.ndarray                 # umbral τ = μ₀ + k·σ₀
    nodes: list[str]                # lista de nodos (mismo orden que arrays)
    k_threshold: float              # multiplicador del umbral usado

    @property
    def core_nodes(self) -> list[str]:
        return [n for n, r in self.roles.items() if r == Role.CORE]

    @property
    def periphery_nodes(self) -> list[str]:
        return [n for n, r in self.roles.items() if r == Role.PERIPHERY]

    @property
    def dissident_nodes(self) -> list[str]:
        return [n for n, r in self.roles.items() if r == Role.DISSIDENT]

    @property
    def neutral_nodes(self) -> list[str]:
        return [n for n, r in self.roles.items() if r == Role.NEUTRAL]

    def summary(self) -> None:
        print("\n=== Núcleo polarizante ===")
        print(f"  Núcleo polarizante : {len(self.core_nodes):3d} nodos")
        print(f"  Periferia alineada : {len(self.periphery_nodes):3d} nodos")
        print(f"  Disidente latente  : {len(self.dissident_nodes):3d} nodos")
        print(f"  Neutral estructural: {len(self.neutral_nodes):3d} nodos")
        print(f"  Umbral τ (μ + {self.k_threshold:.0f}σ): "
              f"media={self.p_null_mean.mean():.3f}, "
              f"std={self.p_null_std.mean():.3f}")
        print(f"\n  Top-10 núcleo:")
        top = sorted(self.core_nodes,
                     key=lambda n: self.p_obs[self.nodes.index(n)],
                     reverse=True)[:10]
        for node in top:
            i = self.nodes.index(node)
            print(f"    {node:30s}  p(i)={self.p_obs[i]:.3f}  τ={self.tau[i]:.3f}")


# ---- Función principal ---------------------------------------------------- #

def compute_polarizing_core(
    A: np.ndarray,
    x: np.ndarray,
    nodes: list[str],
    k_threshold: float = 1.0,
    n_perm: int = 1000,
    seed: int = 42,
    nucleus_percentile: float = 80.0,
) -> CoreResult:
    """
    Calcula el nucleo polarizante con umbral combinado:
      tau_i = max(null_model_i, percentile_global)

    En grafos dispersos el null model produce sigma_0 ~ 0 para la mayoria
    de nodos, haciendo que tau_null ~ 0 y casi todos entren al nucleo.
    El percentile_global corrige esto: solo entran actores con p(i) en el
    top (100 - nucleus_percentile)% entre nodos no-neutrales.

    Parameters
    ----------
    A : np.ndarray
        Matriz de adyacencia signada (n x n).
    x : np.ndarray
        Vector de particion x in {-1, 0, +1}^n.
    nodes : list[str]
        Nombres de los nodos en el mismo orden que A y x.
    k_threshold : float
        Multiplicador del umbral null model: tau = mu_0 + k*sigma_0.
    n_perm : int
        Permutaciones del null model.
    seed : int
        Semilla.
    nucleus_percentile : float
        Percentil minimo de p_obs entre nodos no-neutrales para entrar al
        nucleo. Default 80 -> solo el top-20% por p_obs. Preregistrado.

    Returns
    -------
    CoreResult
    """
    rng = np.random.default_rng(seed)
    n = len(nodes)

    # Score observado: p(i) = x_i * (A @ x)_i
    p_obs = x * (A @ x)

    # Null model: permutar signos preservando estructura
    p_null = np.zeros((n_perm, n))
    for t in range(n_perm):
        A_perm = _permute_signs(A, rng)
        p_null[t] = x * (A_perm @ x)

    mu0    = p_null.mean(axis=0)
    sigma0 = p_null.std(axis=0) + 1e-8
    tau_nm = mu0 + k_threshold * sigma0   # umbral null model

    # Umbral por percentil (corrige fallo del null model en grafos dispersos)
    non_neutral_pobs = p_obs[x != 0]
    tau_pct = (np.percentile(non_neutral_pobs, nucleus_percentile)
               if len(non_neutral_pobs) > 0 else 0.0)

    # Umbral efectivo: el mayor de los dos (mas conservador)
    tau = np.maximum(tau_nm, tau_pct)

    # Frustracion local
    frustration = _local_frustration(A, x)
    med_frust = np.median(frustration[x != 0]) if (x != 0).any() else 0.0

    # Asignar roles
    roles = {}
    for i, node in enumerate(nodes):
        if x[i] == 0:
            roles[node] = Role.NEUTRAL
        elif p_obs[i] >= tau[i]:
            roles[node] = Role.CORE
        elif frustration[i] > med_frust:
            roles[node] = Role.DISSIDENT
        else:
            roles[node] = Role.PERIPHERY

    return CoreResult(
        roles=roles,
        p_obs=p_obs,
        p_null_mean=mu0,
        p_null_std=sigma0,
        tau=tau,
        nodes=nodes,
        k_threshold=k_threshold,
    )


def bimodality_test(p_obs: np.ndarray, x: np.ndarray) -> dict:
    """
    Test de bimodalidad de Hartigan's dip sobre distribución de p(i)
    dentro de los nodos no-neutrales.

    Returns dict con: dip_stat, p_value, is_bimodal.
    Requiere: pip install diptest
    """
    try:
        import diptest
        scores = p_obs[x != 0]
        dip, pval = diptest.diptest(scores)
        return {"dip_stat": dip, "p_value": pval, "is_bimodal": pval < 0.05}
    except ImportError:
        print("[WARNING] diptest no instalado. pip install diptest")
        return {"dip_stat": None, "p_value": None, "is_bimodal": None}


# ---- Helpers -------------------------------------------------------------- #

def _permute_signs(A: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Permuta los signos de A preservando la estructura del grafo.
    Solo afecta los valores ±1 (las aristas existentes).
    """
    A_perm = A.copy()
    # Índices de aristas no-cero (triángulo superior)
    rows, cols = np.triu_indices_from(A, k=1)
    mask = A[rows, cols] != 0
    rows, cols = rows[mask], cols[mask]

    if len(rows) == 0:
        return A_perm

    signs = A[rows, cols].copy()
    perm_idx = rng.permutation(len(signs))
    perm_signs = signs[perm_idx]

    A_perm[rows, cols] = perm_signs
    A_perm[cols, rows] = perm_signs   # simétrica

    return A_perm


def _local_frustration(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Frustración local del nodo i: fracción de aristas de i que
    contradicen la partición x.

    Una arista (i,j) con A[i,j] > 0 es consistente si x[i] == x[j].
    Una arista (i,j) con A[i,j] < 0 es consistente si x[i] != x[j].
    """
    n = len(x)
    frustration = np.zeros(n)

    for i in range(n):
        neighbors = np.where(A[i] != 0)[0]
        if len(neighbors) == 0:
            continue

        frustrated = 0
        for j in neighbors:
            sign = A[i, j]
            same_block = (x[i] == x[j]) and (x[i] != 0) and (x[j] != 0)
            if sign > 0 and not same_block:
                frustrated += 1   # amigos en bloques distintos
            elif sign < 0 and same_block:
                frustrated += 1   # enemigos en el mismo bloque

        frustration[i] = frustrated / len(neighbors)

    return frustration
