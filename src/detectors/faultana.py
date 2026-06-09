"""
detectors/faultana.py
=====================
FAULTANA — Fraxanet et al. (2024). Placeholder.

ESTADO: NO IMPLEMENTADO — requiere código del paper original.

Opciones para obtener el código:
  1. Repo público de Fraxanet en GitHub (buscar "faultana signed networks")
  2. Contactar a Naim Bro (coautor de Bro et al. 2026 — puede tener el código)
  3. Contactar directamente a Fraxanet et al.

Una vez disponible, reemplazar run_faultana() con la implementación real.

Referencia:
    Fraxanet et al. (2024). "Unpacking Polarization: Antagonism and Alignment
    in Signed Networks of Online Interaction". Proc. ACL 2024.
"""

import networkx as nx
from dataclasses import dataclass
import numpy as np


@dataclass
class FAULTANAResult:
    partition: dict[str, int]   # nodo → 1 | 2 (sin neutrales, k=2 fijo)
    x: np.ndarray
    antagonism: float           # fracción aristas negativas entre bloques
    alignment: float            # fracción aristas positivas dentro de bloques
    sai: float                  # SAI = antagonism × alignment
    frustration: float          # frustración global de la bipartición


def run_faultana(G: nx.Graph) -> FAULTANAResult:
    """
    PLACEHOLDER — lanza NotImplementedError hasta que haya código real.

    Para activar:
      1. Obtener implementación de FAULTANA
      2. Reemplazar este bloque con la llamada real
      3. Cambiar status: 'pending' → 'active' en config/pipelines.yaml
    """
    raise NotImplementedError(
        "FAULTANA no implementado aún.\n"
        "Ver src/detectors/faultana.py para instrucciones.\n"
        "Pipeline alternativo: usar P2 (PCD) en su lugar."
    )
