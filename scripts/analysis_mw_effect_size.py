"""
scripts/analysis_mw_effect_size.py
==================================
[PEER REVIEW — punto 4] Tamaño de efecto del test de estabilidad pre/post
estallido (H04).

El test de Mann-Whitney sobre las correlaciones de eigenvector consecutivas
(estabilidad del eje de clivaje) da p = 0.112 (una cola, H1: mediana_post >
mediana_pre), no significativo. Un p-valor solo dice "no rechazamos H0"; el
review pide CUANTIFICAR el efecto y la potencia:

  - Cliff's delta (δ): tamaño de efecto no paramétrico, robusto, en [-1, 1].
        δ = (#(post>pre) - #(post<pre)) / (n_pre * n_post)
        |δ| < 0.147 insignificante · <0.33 pequeño · <0.474 mediano · resto grande
        (umbrales de Romano et al. 2006). Relación exacta con U:
        δ = 2*U / (n1*n2) - 1.
  - IC bootstrap del 95% para δ (resampleo con reemplazo de cada grupo).
  - Nota de potencia: n_pre = 11 vs n_post = 13 es muy chico; calculamos la
    potencia aproximada para detectar el δ observado a α=0.05 (una cola)
    vía simulación, para contextualizar el p=0.112.

Entrada: results/stage4_H04_stability.csv  (columna eigvec_corr)
Split:   breakpoint = 2019-H2 (idéntico a metrics/temporal.py)
Salida:  results/analysis_mw_effect_size.json
Uso:     set PYTHONIOENCODING=utf-8 && python scripts/analysis_mw_effect_size.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

EXP = Path(__file__).resolve().parents[1]

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

RESULTS = EXP / "results"
BREAKPOINT = "2019-H2"
N_BOOT = 20000
SEED = 42


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta de b respecto a a: P(b>a) - P(b<a)."""
    diff = b[:, None] - a[None, :]
    return float((np.sign(diff)).sum() / (len(a) * len(b)))


def interpret_delta(d: float) -> str:
    ad = abs(d)
    if ad < 0.147:
        return "insignificante"
    if ad < 0.330:
        return "pequeno"
    if ad < 0.474:
        return "mediano"
    return "grande"


def main() -> None:
    path = RESULTS / "stage4_H04_stability.csv"
    if not path.exists():
        raise SystemExit(f"falta {path}")

    df = pd.read_csv(path)
    corr = df["eigvec_corr"].dropna().to_numpy()

    # Split idéntico a compute_temporal_stability: periodos ordenados,
    # bp_idx = índice de 2019-H2; pre = corrs antes, post = desde bp_idx.
    periods = sorted(df["period"].tolist())
    bp_idx = periods.index(BREAKPOINT)
    pre = corr[:bp_idx]
    post = corr[bp_idx:]
    n1, n2 = len(pre), len(post)

    # Mann-Whitney (una cola: post > pre, como en la tesis) y dos colas
    U_less, p_less = mannwhitneyu(pre, post, alternative="less")
    U_ts, p_ts = mannwhitneyu(pre, post, alternative="two-sided")

    # Cliff's delta (post vs pre): positivo => post tiende a ser mayor
    delta = cliffs_delta(pre, post)
    # Verificación vía U: delta = 2*U/(n1 n2) - 1  (U = U de 'post' sobre 'pre')
    U_post = n1 * n2 - U_less   # U_less es U(pre,post)
    delta_fromU = 2.0 * U_post / (n1 * n2) - 1.0

    rng = np.random.default_rng(SEED)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ra = rng.choice(pre, size=n1, replace=True)
        rb = rng.choice(post, size=n2, replace=True)
        boot[i] = cliffs_delta(ra, rb)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    # Potencia aproximada por simulación: bajo la hipótesis de que las dos
    # poblaciones son las muestras observadas, ¿con qué frecuencia un
    # remuestreo (n1,n2) da p_less < 0.05? (potencia para el efecto observado)
    n_pow = 5000
    hits = 0
    for _ in range(n_pow):
        ra = rng.choice(pre, size=n1, replace=True)
        rb = rng.choice(post, size=n2, replace=True)
        if len(np.unique(np.concatenate([ra, rb]))) < 2:
            continue
        try:
            _, pp = mannwhitneyu(ra, rb, alternative="less")
            if pp < 0.05:
                hits += 1
        except ValueError:
            pass
    power_obs = hits / n_pow

    result = {
        "test": "Mann-Whitney U, estabilidad eigenvector pre/post 2019-H2",
        "n_pre": n1,
        "n_post": n2,
        "mean_pre": round(float(pre.mean()), 4),
        "mean_post": round(float(post.mean()), 4),
        "median_pre": round(float(np.median(pre)), 4),
        "median_post": round(float(np.median(post)), 4),
        "U_pre_vs_post": float(U_less),
        "p_one_sided_less": round(float(p_less), 4),
        "p_two_sided": round(float(p_ts), 4),
        "cliffs_delta": round(delta, 4),
        "cliffs_delta_check_fromU": round(delta_fromU, 4),
        "delta_magnitude": interpret_delta(delta),
        "delta_CI95_boot": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "ci_includes_zero": bool(ci_lo <= 0 <= ci_hi),
        "power_for_observed_effect_alpha05": round(power_obs, 3),
        "n_boot": N_BOOT,
    }

    out_path = RESULTS / "analysis_mw_effect_size.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    print("\n" + "=" * 72)
    print("PUNTO 4 — TAMANO DE EFECTO MANN-WHITNEY (estabilidad pre/post 2019-H2)")
    print("=" * 72)
    print(f"  n_pre = {n1}   n_post = {n2}")
    print(f"  medias  : pre = {pre.mean():.4f}   post = {post.mean():.4f}")
    print(f"  medianas: pre = {np.median(pre):.4f}   post = {np.median(post):.4f}")
    print(f"\n  Mann-Whitney U (pre vs post) = {U_less:.1f}")
    print(f"    p (una cola, post>pre) = {p_less:.4f}   "
          f"p (dos colas) = {p_ts:.4f}")
    print(f"\n  Cliff's delta = {delta:+.4f}  [{interpret_delta(delta)}]")
    print(f"    (verificación vía U: {delta_fromU:+.4f})")
    print(f"    IC 95% bootstrap = [{ci_lo:+.4f}, {ci_hi:+.4f}]  "
          f"(incluye 0: {'SI' if ci_lo <= 0 <= ci_hi else 'NO'})")
    print(f"\n  Potencia para el efecto observado (alpha=0.05, 1 cola) ~ "
          f"{power_obs:.1%}")
    print(f"    => con n={n1}+{n2} el test esta SUB-POTENCIADO; un p=0.112 NO")
    print(f"       implica ausencia de efecto.")
    print(f"\n  -> Guardado: {out_path}")


if __name__ == "__main__":
    main()
