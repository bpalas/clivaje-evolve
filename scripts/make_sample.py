"""
scripts/make_sample.py
======================
Genera un sample chico y reproducible del edgelist crudo para correr el
pipeline COMPLETO (stages 0-4) end-to-end en segundos. Sirve de test de
integración y de onboarding — el crudo (2 GB) no se versiona (tamaño +
licencia IMFD), pero este sample sí.

Lee SOLO las 6 columnas que el loader necesita (no `body`/`title`, que son
el 95 % del peso) y por chunks, para no cargar el crudo entero en memoria.

Uso:
    python scripts/make_sample.py --raw "D:/ruta/al/edgelist_grande_full.csv"

Salida:
    data/sample/edgelist_sample.csv   (formato csc-2026, ~pocos MB)

NOTA: es un sample de conveniencia (cubre 2019-2021, el periodo denso), NO
una muestra estadísticamente representativa. Su único fin es ejercitar el
pipeline de punta a punta de forma reproducible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

USECOLS = [
    "from_node_label", "to_node_label", "sentiment",
    "tema_local", "publish_date", "confianza",
]
REPO = Path(__file__).resolve().parents[2]   # experiments/scripts/ -> repo root
DEFAULT_OUT = str(REPO / "data" / "sample" / "edgelist_sample.csv")
DEFAULT_RAW = "D:/github/csc 2026/edgelists/edgelist_grande_full.csv"
RANGE = ("2019-01-01", "2021-12-31")   # periodo denso: estallido + constituyente
TARGET = 20_000                        # aristas objetivo del sample
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW, help="ruta al edgelist crudo")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--target", type=int, default=TARGET)
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        raise SystemExit(f"[ERROR] crudo no encontrado: {raw}")

    print(f"[1/3] Leyendo {raw.name} por chunks (solo {len(USECOLS)} columnas)...")
    keep = []
    collected = 0
    for ch in pd.read_csv(raw, usecols=USECOLS, chunksize=200_000, low_memory=False):
        ch = ch[ch["confianza"].isin(["alta", "media"])].copy()
        ch["publish_date"] = pd.to_datetime(ch["publish_date"], errors="coerce")
        ch = ch.dropna(subset=["publish_date"])
        ch = ch[(ch["publish_date"] >= RANGE[0]) & (ch["publish_date"] <= RANGE[1])]
        if len(ch):
            keep.append(ch)
            collected += len(ch)
        if collected > args.target * 5:   # junta de sobra para muestrear
            break

    df = pd.concat(keep, ignore_index=True)
    df = df[df["from_node_label"].astype(str).str.strip()
            != df["to_node_label"].astype(str).str.strip()]
    print(f"      candidatas en rango {RANGE[0]}..{RANGE[1]}: {len(df):,}")

    print("[2/3] Muestreo estratificado por semestre...")
    sem = (df["publish_date"].dt.year.astype(str) + "-H"
           + np.where(df["publish_date"].dt.month <= 6, "1", "2"))
    per_sem = max(1, args.target // sem.nunique())
    sample = (df.assign(_sem=sem)
                .groupby("_sem", group_keys=False)[df.columns.tolist()]
                .apply(lambda g: g.sample(min(len(g), per_sem), random_state=SEED))
                .reset_index(drop=True))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)

    print(f"[3/3] Guardado: {out}  ({len(sample):,} aristas, "
          f"{out.stat().st_size/1e6:.2f} MB)")
    print(f"      rango: {sample['publish_date'].min().date()} "
          f"-> {sample['publish_date'].max().date()}")
    print(f"      semestres cubiertos: {sorted(sem.unique())}")


if __name__ == "__main__":
    main()
