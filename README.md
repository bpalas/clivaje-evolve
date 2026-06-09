# Experiments — pipeline de redes signadas de élite chilena

Compendio de código de la tesis: construye una red signada desde texto y la
analiza en 25 cortes semestrales (detección de comunidades polarizadas, núcleo
organizador, alineación temática, estabilidad temporal).

## Cómo correr (3 pasos)

```bash
# 1. Entorno
pip install -r requirements.txt

# 2. Test E2E sobre el sample chico versionado (no necesita el crudo de 2 GB)
python -m pytest tests/ -q
#    o el smoke test directo:
python tests/test_e2e_sample.py

# 3. Pipeline completo sobre el sample (escribe en results_sample/, no pisa results/)
python run.py --edges ../data/sample/edgelist_sample.csv --results-dir results_sample
```

Para reproducir los **resultados de la tesis**, los stages 1–4 leen
`results/stage0_clean.parquet` (versionado); el crudo solo hace falta para
regenerar ese parquet (`--force-stage 0`). Ver `../data/MANIFEST.md`.

## Pipeline (`run.py`, 5 stages)

| Stage | Qué hace | Hipótesis | Salida |
|---|---|---|---|
| 0 | Carga, filtra confianza, descarta neutrales/self-loops | — | `stage0_clean.parquet` |
| 1 | Detección PCD + Eigensign por snapshot, métricas | H01 | `stage1_detection/H01_benchmark.csv` |
| 2 | Núcleo polarizante: p(i), null model, taxonomía de roles | H03 | `stage2_nucleus/` |
| 3 | Align_T por macro-tema (fracción de aristas) + null model | H02b | `stage3_H02b_align_t.csv` |
| 4 | Estabilidad: corr. del eigenvector dominante de A + D_eff | H04 | `stage4_H04_stability.csv` |

```bash
python run.py --edges <edgelist.csv>            # todo
python run.py --edges <...> --stages 0 1        # solo algunos stages
python run.py --edges <...> --force-stage 3     # re-correr un stage cacheado
python run.py --edges <...> --results-dir tmp   # salida alternativa
```

## Estructura

```
experiments/
├── run.py                 # orquestador de los 5 stages
├── requirements.txt       # dependencias pinneadas
├── src/
│   ├── data/              # loader (formatos csc-2026 y canónico)
│   ├── graph/             # builder de redes signadas (snapshots, temas)
│   ├── detectors/         # pcd, eigensign, faultana
│   ├── metrics/           # structural, alignment (Align_T), temporal
│   ├── core/              # polarizing_core (núcleo, roles)
│   └── viz/
├── scripts/               # make_sample, benchmark, figuras, sensibilidad
├── tests/                 # test_align_t (M4), test_e2e_sample (integración)
└── results/               # outputs versionados (parquet canónico + resultados)
```

## Notas de reproducibilidad

- Parámetros preregistrados (no cambiar tras ver datos): `alpha=1.0`, `beta=0.01`,
  `n_restarts=10`, `n_perm=1000`, `k_threshold=1.0`, `seed=42`.
- Definiciones y derivaciones matemáticas (single source of truth): `../maths/derivaciones.md`.
- En Windows, los prints usan UTF-8 (ver `run.py`); si corrés un script suelto y
  ves `UnicodeEncodeError`, exportá `PYTHONIOENCODING=utf-8`.

## Separar como repo propio (research compendium)

Este directorio está pensado para extraerse a su propio repo el día de la
publicación, con `git subtree split --prefix=experiments -b experiments-repo`
(preserva la historia). Antes del split, resolver dos dependencias del repo padre:

1. **Sample de test:** vive en `../data/sample/edgelist_sample.csv`. Moverlo a
   `experiments/data/sample/` y ajustar los paths en `tests/test_e2e_sample.py`,
   `scripts/make_sample.py`, `scripts/benchmark.py`.
2. **CI:** mover `../.github/workflows/tests.yml` a `experiments/.github/workflows/`
   y quitar el `working-directory: experiments`.

Ya incluidos para standalone: `LICENSE` (MIT, código), `pyproject.toml`,
`requirements.txt` pinneado, `tests/`, README. El corpus crudo nunca viaja
(licencia IMFD — ver `../data/README.md`).
