"""
data/loader.py
==============
Carga el corpus de aristas signadas.

Soporta dos formatos de entrada:

  1. Formato canónico (tesis):
       actor_1, actor_2, sign (+1/-1), topic, date, article_id

  2. Formato csc-2026 (pipeline de extracción Benjamín):
       from_node_label, to_node_label, sentiment (positive/negative/neutral),
       tema_local, publish_date, confianza (alta/media/baja), base_atribucion

La función `load_edges()` detecta el formato automáticamente y normaliza
al formato canónico. La función `load_edges_csc()` es el adaptador explícito.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path


# ---- Constantes ------------------------------------------------------------ #

SIGN_MAP = {
    "positive": 1, "negativo": -1, "negative": -1,
    "positivo": 1, "neutral": 0,   "neutro": 0,
    1: 1, -1: -1, 0: 0,
}

CANONICAL_COLS = {"actor_1", "actor_2", "sign", "date"}

# Columnas del pipeline csc-2026
CSC_COL_MAP = {
    "from_node_label": "actor_1",
    "to_node_label":   "actor_2",
    "sentiment":       "sign",
    "tema_local":      "topic",
    "publish_date":    "date",
}

# Niveles de confianza a incluir (descartar "baja" por defecto)
DEFAULT_CONFIANZA = {"alta", "media"}


# ---- Funciones principales ------------------------------------------------- #

def load_edges(
    path: str | Path,
    min_date: str = None,
    max_date: str = None,
    drop_neutral: bool = True,
) -> pd.DataFrame:
    """
    Carga aristas signadas desde CSV. Detecta formato automáticamente.

    Returns
    -------
    pd.DataFrame con columnas: actor_1, actor_2, sign, topic, date, article_id
    """
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)

    # Detectar formato
    if "from_node_label" in df.columns:
        df = _normalize_csc_format(df)
    else:
        df = _normalize_canonical_format(df)

    # Filtros temporales
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    if min_date:
        df = df[df["date"] >= pd.to_datetime(min_date)]
    if max_date:
        df = df[df["date"] <= pd.to_datetime(max_date)]

    # Descartar neutrales
    if drop_neutral:
        df = df[df["sign"] != 0]

    # Eliminar self-loops
    df = df[df["actor_1"] != df["actor_2"]]

    df = df.reset_index(drop=True)

    _print_summary(df)
    return df


def load_edges_csc(
    path: str | Path,
    confianza: set[str] = DEFAULT_CONFIANZA,
    min_date: str = None,
    max_date: str = None,
    drop_neutral: bool = True,
) -> pd.DataFrame:
    """
    Adaptador explícito para el formato del pipeline csc-2026.

    Aplica filtro de calidad por `confianza` (alta/media/baja).
    """
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)

    # Filtro de confianza antes de todo
    if "confianza" in df.columns:
        before = len(df)
        df = df[df["confianza"].isin(confianza)]
        print(f"[OK] Filtro confianza {confianza}: {before:,} -> {len(df):,} aristas")

    df = _normalize_csc_format(df)

    # Filtros temporales
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    if min_date:
        df = df[df["date"] >= pd.to_datetime(min_date)]
    if max_date:
        df = df[df["date"] <= pd.to_datetime(max_date)]

    if drop_neutral:
        df = df[df["sign"] != 0]

    df = df[df["actor_1"] != df["actor_2"]]
    df = df.reset_index(drop=True)

    _print_summary(df)
    return df


# ---- Normalización --------------------------------------------------------- #

def _normalize_csc_format(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas del pipeline csc-2026 al formato canónico."""
    # Renombrar solo las que existen
    rename = {k: v for k, v in CSC_COL_MAP.items() if k in df.columns}
    df = df.rename(columns=rename)

    # Mapear sentiment -> int sign
    if "sign" in df.columns and df["sign"].dtype == object:
        df["sign"] = df["sign"].str.lower().map(SIGN_MAP).fillna(0).astype(int)

    # Columnas faltantes con defaults
    if "topic" not in df.columns:
        df["topic"] = "otro"
    if "article_id" not in df.columns:
        df["article_id"] = df.index.astype(str)

    # Normalizar nombres de actores
    for col in ("actor_1", "actor_2"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    # Normalizar temas: quitar acentos básicos, lowercase
    df["topic"] = df["topic"].astype(str).str.strip().str.lower()

    return df[["actor_1", "actor_2", "sign", "topic", "date", "article_id"]].copy()


def _normalize_canonical_format(df: pd.DataFrame) -> pd.DataFrame:
    """Valida y normaliza el formato canónico."""
    missing = CANONICAL_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}")

    # Mapear sign si es texto
    if df["sign"].dtype == object:
        df["sign"] = df["sign"].str.lower().map(SIGN_MAP).fillna(0).astype(int)
    else:
        df["sign"] = df["sign"].astype(int)

    if "topic" not in df.columns:
        df["topic"] = "otro"
    if "article_id" not in df.columns:
        df["article_id"] = df.index.astype(str)

    for col in ("actor_1", "actor_2"):
        df[col] = df[col].astype(str).str.strip().str.lower()

    df["topic"] = df["topic"].astype(str).str.strip().str.lower()

    return df[["actor_1", "actor_2", "sign", "topic", "date", "article_id"]].copy()


# ---- Utilidades ------------------------------------------------------------ #

def _print_summary(df: pd.DataFrame) -> None:
    n_pos = (df["sign"] == 1).sum()
    n_neg = (df["sign"] == -1).sum()
    actors = pd.concat([df["actor_1"], df["actor_2"]]).nunique()
    print(f"[OK] {len(df):,} aristas · "
          f"+ {n_pos:,} ({n_pos/len(df):.0%}) · "
          f"- {n_neg:,} ({n_neg/len(df):.0%}) · "
          f"{actors:,} actores · "
          f"{df['date'].min().date()} -> {df['date'].max().date()}")


def summary(df: pd.DataFrame) -> None:
    """Imprime estadísticas descriptivas del corpus."""
    print("\n=== Resumen del corpus ===")
    print(f"  Aristas totales   : {len(df):,}")
    print(f"  Positivas         : {(df['sign']==1).sum():,} ({(df['sign']==1).mean():.1%})")
    print(f"  Negativas         : {(df['sign']==-1).sum():,} ({(df['sign']==-1).mean():.1%})")
    print(f"  Actores únicos    : {pd.concat([df['actor_1'], df['actor_2']]).nunique():,}")
    if "topic" in df.columns:
        print(f"  Top temas         : {df['topic'].value_counts().head(5).to_dict()}")
    print(f"  Rango temporal    : {df['date'].min().date()} -> {df['date'].max().date()}")
