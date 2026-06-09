"""
scripts/analysis_spectral_weight.py
===================================
[PEER REVIEW — punto 1] Peso espectral del eje dominante.

Para cada snapshot semestral de la adyacencia signada A:
  w1   = |lambda_1| / sum_k |lambda_k|     (peso del modo dominante)
  gap  = (lambda_1 - lambda_2) / lambda_1  (gap relativo entre los dos
                                            mayores eigenvalores ALGEBRAICOS)

Pregunta del review: si D_eff > 100 (muchos modos con peso no nulo), ¿es
defendible la bipartición k=2? La respuesta depende de cuánto domina el
PRIMER eje. D_eff penaliza la cola larga de modos diminutos; w1 mide
directamente la fracción de "energía" espectral capturada por el eje de
clivaje. Un w1 pequeño en valor absoluto pero un gap grande respecto al
segundo modo indica que, aunque hay muchos modos, ninguno compite con el
primero — la bipartición k=2 es el corte natural.

NOTA sobre lambda_1: usamos el eigenvalor de mayor MAGNITUD para w1
(consistente con la definición de D_eff en src/metrics: w_k = |lambda_k|/sum).
Para el gap reportamos el de los dos mayores ALGEBRAICOS (lambda_max,
lambda_2), que es el eje que maximiza x^T A x (EigenSign), coherente con
el resto del pipeline.

Salida: results/analysis_spectral_weight.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_spectral_weight.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from graph.builder import build_snapshots, sparse_adjacency_matrix  # noqa: E402

RESULTS = EXP / "results"
MIN_NODES = 5   # mismo umbral que stage1/stage4


def main() -> None:
    parquet = RESULTS / "stage0_clean.parquet"
    if not parquet.exists():
        raise SystemExit(f"falta {parquet}")

    df = pd.read_parquet(parquet)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)

    rows = []
    for period, G in sorted(snaps.items()):
        n = G.number_of_nodes()
        if n < MIN_NODES:
            continue
        A, _ = sparse_adjacency_matrix(G)
        # Espectro completo y exacto (matrices simétricas pequeñas/medianas).
        ev = np.linalg.eigvalsh(A.toarray())        # ascendente

        abs_ev = np.abs(ev)
        total = abs_ev.sum()
        if total < 1e-12:
            continue

        # w1 = peso del modo de mayor magnitud (coherente con D_eff)
        w_sorted = np.sort(abs_ev)[::-1]            # magnitudes descendente
        w1 = w_sorted[0] / total
        w2 = w_sorted[1] / total if len(w_sorted) > 1 else 0.0

        # gap relativo entre los DOS mayores eigenvalores ALGEBRAICOS
        lam_max = ev[-1]
        lam_2   = ev[-2] if len(ev) > 1 else 0.0
        gap_rel = (lam_max - lam_2) / lam_max if lam_max > 1e-12 else np.nan

        # D_eff (recomputado aquí para tener todo en un mismo CSV auditable)
        w = abs_ev / total
        w = w[w > 1e-12]
        d_eff = float(np.exp(-np.sum(w * np.log(w))))

        lam_min = float(ev[0])
        rows.append({
            "period":   period,
            "n_nodes":  n,
            "lambda_max": round(float(lam_max), 4),
            "lambda_2":   round(float(lam_2), 4),
            "lambda_min": round(lam_min, 4),
            "w1":         round(float(w1), 4),
            "w2":         round(float(w2), 4),
            "w1_over_w2": round(float(w1 / w2), 3) if w2 > 0 else np.nan,
            # Diagnósticos directos para la decisión k=2:
            "lmax_over_l2":     round(float(lam_max / lam_2), 3) if lam_2 > 1e-9 else np.nan,
            "lmax_over_absmin": round(float(lam_max / abs(lam_min)), 3) if abs(lam_min) > 1e-9 else np.nan,
            "gap_rel":    round(float(gap_rel), 4),
            "D_eff":      round(d_eff, 2),
        })

    out = pd.DataFrame(rows)
    out_path = RESULTS / "analysis_spectral_weight.csv"
    out.to_csv(out_path, index=False)

    w1 = out["w1"].to_numpy()
    gap = out["gap_rel"].to_numpy()

    print("\n" + "=" * 72)
    print("PUNTO 1 — PESO ESPECTRAL DEL EJE DOMINANTE")
    print("=" * 72)
    print(out.to_string(index=False))

    print("\n--- Resumen ---")
    print(f"  Snapshots analizados : {len(out)}")
    print(f"  w1 medio             : {w1.mean():.4f}  (fracción de masa espectral"
          f" del modo dominante; baja por la cola de modos ~0 que infla D_eff)")
    print(f"  w1 rango             : [{w1.min():.4f}, {w1.max():.4f}]")
    print(f"  gap_rel medio        : {gap.mean():.4f}  ((lambda_max-lambda_2)/lambda_max)")
    print(f"  lambda_max/lambda_2  : {out['lmax_over_l2'].mean():.2f}  "
          f"(eje de clivaje vs 2do modo algebraico — DIAGNÓSTICO k=2)")
    print(f"  lambda_max/|lambda_min|: {out['lmax_over_absmin'].mean():.2f}  "
          f"(modo asortativo/clivaje vs modo heterofílico)")
    n_dom = int((out["lambda_max"] > out["lambda_min"].abs()).sum())
    print(f"  Snapshots con lambda_max > |lambda_min|: {n_dom}/{len(out)}  "
          f"(el eje homofílico domina => 'LA' correcto, k=2 defendible)")

    r21 = out[out["period"] == "2021-H2"]
    if not r21.empty:
        r = r21.iloc[0]
        print(f"\n  2021-H2: w1={r['w1']:.4f}  w2={r['w2']:.4f}  "
              f"w1/w2={r['w1_over_w2']:.2f}  gap_rel={r['gap_rel']:.4f}  "
              f"D_eff={r['D_eff']:.1f}  (n={int(r['n_nodes'])})")

    # ¿gap > 0 en todos? ¿lambda_max es siempre el algebraico dominante?
    n_gap_pos = int((gap > 0).sum())
    print(f"\n  Snapshots con gap_rel > 0 (lambda_max separado del 2do): "
          f"{n_gap_pos}/{len(out)}")
    print(f"\n  -> Guardado: {out_path}")


if __name__ == "__main__":
    main()
