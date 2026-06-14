# Diagnóstico: ¿por qué estamos estancados?

_Análisis sobre los resultados versionados en `results/` y `results/swarm/` (junio 2026)._

**Respuesta corta:** el estancamiento no es de un solo lugar; son tres capas
apiladas. (1) El bucle evolutivo nunca evolucionó — corrimos el mismo baseline 9
veces. (2) La extracción base de relaciones tiene precisión de 0.19 (≈80% de
falsos positivos), así que el grafo signado se construye sobre datos ruidosos.
(3) De las 4 hipótesis de la tesis, solo una (H02b, alineación temática) da un
resultado limpio; H01, H03 y H04 fallan o quedan confundidas — en parte
arrastradas por (1) y (2).

---

## Capa 1 — El bucle evolutivo está muerto

Las 9 entradas de `results/swarm/history.jsonl` tienen **una sola config
distinta** (mismo hash). `prompt_text`, `few_shots` (siempre `[]`),
`architecture` (`one_pass`), `rubric_weights` y `model` (`gemini-2.5-flash`) son
idénticos en todas. El "mutador" no generó ni un candidato nuevo.

| Campo | Valores distintos en 9 corridas |
|---|---|
| prompt_text | 1 |
| few_shots | 1 |
| architecture | 1 |
| rubric_weights | 1 |
| model | 1 |

Lo que parecía mejora es **ruido de muestreo**: el score oscila entre 0.5066 y
0.5543 (spread 0.048) sin tendencia, y el "mejor" cayó por azar en la iteración 1.

```
F1_rel por entrada: [0.284, 0.234, 0.265, 0.247, 0.216, 0.308, 0.227, 0.272, 0.255]
```

> **Por eso "hicimos varias pruebas sin resultados": las pruebas no eran
> distintas.** Corrimos el seed una y otra vez.

---

## Capa 2 — La extracción base es ruidosa

Métricas del mejor config (`results/swarm/best_config.json` + history):

| Métrica | Valor | Lectura |
|---|---|---|
| Polarity_acc | ~0.85 | bien |
| F1_ent | ~0.52 | medio |
| Recall_rel | ~0.40 | medio |
| **Precision_rel** | **~0.19** | **~4 de cada 5 relaciones son falsos positivos** |
| F1_rel (40% del score) | ~0.25 | arrastrado por la precisión |

El modelo **alucina relaciones**. Eso significa que el grafo signado de entrada a
todo el pipeline downstream está lleno de aristas espurias.

---

## Capa 3 — Las hipótesis de la tesis (H01–H04)

### H01 — ¿convergen PCD y Eigensign?  ❌ NO
- ARI medio **0.026** (≤0 en **9/25** periodos), NMI medio **0.14**.
- La comunidad de PCD es **7.1× más grande** que la de Eigensign (185 vs 26 nodos).
- Los dos métodos miden cosas distintas; no hay convergencia que reportar.

### H02b — alineación temática (Align_T)  ✅ SÍ (el resultado real)
- **15/15** macro-temas significativos (q<0.05), z medio **10.9** (rango 5.1–16.0).
- Confirmado también en `alignment_null.csv` (G_entero con z~10–14 por periodo).
- **Este es el hallazgo sólido.** Conviene construir la narrativa alrededor de él.

### H03 — ¿el "núcleo polarizante" p(i) es un constructo nuevo?  ⚠️ CONFUNDIDO
- p(i) está explicado en **R²=0.93** (media; min 0.84, max 0.98) por el **grado**.
- El **73%** del top-20 del núcleo son los mismos nodos de mayor grado.
- Riesgo fuerte: el "núcleo" es, en gran parte, una reescritura de "los nodos más
  conectados". Difícil sostener novedad sin controlar por grado.

### H04 — ¿hay un breakpoint estructural en 2016-H2?  ❌ NO
- Correlación del eigenvector dominante: media **0.715** (rango 0.45–0.84) —
  estabilidad moderada, pero…
- Test de Mann-Whitney del breakpoint: **p = 0.112** → no significativo.

---

## Cómo se conectan las capas

La precisión de 0.19 (capa 2) explica buena parte de las fallas downstream:
con ~80% de aristas falsas, (a) los detectores de comunidad no van a coincidir
(**H01**), (b) las aristas espurias se enganchan a quien más se menciona = el
grado, colapsando el núcleo sobre el grado (**H03**), y (c) la estructura
temporal se lava (**H04**). El bucle evolutivo roto (capa 1) es justo lo que
debería estar subiendo esa precisión — y no corrió.

## Orden de ataque sugerido

1. **Arreglar el mutador del swarm** (no está en este repo; vive en el harness
   estilo RoboPhD). Sin candidatos nuevos no hay búsqueda.
2. **Subir Precision_rel** — es el techo del F1 y contamina todo lo demás.
3. **Re-correr H01/H03/H04 con el grafo mejorado** y, para H03, reportar p(i)
   *controlando por grado* (residuos), no en crudo.
4. **Capitalizar H02b**, que ya es un resultado publicable.
