"""
scripts/family_experiment.py
============================
EXPERIMENTO (re-scope): re-mapear los temas crudos (tema_local, 62k unicos) a
FAMILIAS de issues teoricamente fundadas (economico / valorico / seguridad /
institucional), cubriendo mucho mas que el 46% del macro-mapeo actual, y testear
cross-cutting vs reinforcing: ¿las familias colapsan en un eje (alineacion ~igual)
o cruzan (alineaciones distintas)?

Familias (Kitschelt/Bornschier + institucional):
  economico    : redistributivo/material/bienestar (impuestos, pensiones, trabajo, salud, educacion, energia, litio...)
  valorico     : moral/identidad/memoria/postmaterial (aborto, genero, DDHH, dictadura, indigena, ambiente...)
  seguridad    : orden/seguridad/migracion (delincuencia, narco, migracion, estado de excepcion...)
  institucional: poder/procedimental/probidad (elecciones, gabinete, constitucional, corrupcion, partidos...)
  otro         : sin clasificar (residual)

Uso:
  python scripts/family_experiment.py --map-only     # solo coverage + muestra (rapido)
  python scripts/family_experiment.py --limit 3      # analisis en 3 periodos
  python scripts/family_experiment.py                # 25 periodos
"""

from __future__ import annotations
import sys, argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from graph.builder      import build_signed_graph, sparse_adjacency_matrix
from detectors.pcd      import run_pcd
from metrics.alignment  import compute_align_T_edges
import networkx as nx

DATA = ROOT / "results" / "stage0_with_macrotopics.parquet"
ALPHA, BETA, SEED = 1.0, 0.01, 42

# Mapa ordenado: primera familia que matchea gana. Especificos antes que genericos.
FAMILIES = {
  "valorico": [
    "aborto","matrimonio igualitario","género","genero","identidad","lgbt",
    "diversidad sexual","objeción de conciencia","objecion de conciencia",
    "derechos humanos","ddhh","memoria","golpe de estado","dictadura","pinochet",
    "indígena","indigena","mapuche","catrillanca","pueblos originarios","wallmapu",
    "feminis","eutanasia","medioambiente","ambiental","escazú","escazu",
    "cambio climático","cambio climatico","animal","conmemoración","derechos civiles",
  ],
  "seguridad": [
    "seguridad","delincuencia","narco","crimen","criminal","control preventivo",
    "naín","nain","retamal","estado de excepción","estado de excepcion",
    "estado de emergencia","militar","carabineros","policí","policia","fuerzas armadas",
    "migra","frontera","expulsión","expulsion","terroris","orden público","orden publico",
    "portonazo","secuestro","homicidio","armas","crimen organizado",
  ],
  "economico": [
    "tributari","impuesto","pension","afp","previsional","jubilac","laboral",
    "salario","sueldo","empleo","cae","retiro","fondos","10%","tarifa","eléctric",
    "electric","subsidio","bono","pgu","sala cuna","litio","pesca","miner","cobre",
    "económic","economia","economía","presupuesto","deuda","inflación","inflacion",
    "royalty","educac","universidad","escolar","salud","isapre","fonasa","gratuidad",
    "vivienda","arriendo","agricultura","reactivación","reactivacion","fmi","crecimiento",
    "jornada laboral","negociación","reforma de pensiones","reforma previsional",
  ],
  "institucional": [
    "acusación constitucional","acusacion constitucional","constituyente",
    "constitucional","plebiscito","gabinete","ministeri","elección","eleccion",
    "electoral","primarias","segunda vuelta","candidat","campaña","campana","voto",
    "parlament","senado","cámara","camara","diputad","censura","mesa","fiscal",
    "nombramiento","designación","designacion","corrupción","corrupcion","convenios",
    "caval","corpesca","audios","democracia viva","monsalve","probidad",
    "financiamiento","ética","etica","reelección","reeleccion","descentralización",
    "descentralizacion","gobernador","partido","coalición","coalicion","oposición",
    "oposicion","oficialismo","pacto","acuerdo","traspaso de mando","transición",
    "transicion","indulto","amnistía","amnistia","conflicto de interés","caso ",
  ],
}

def fam(topic: str) -> str:
    t = str(topic).lower()
    for f, kws in FAMILIES.items():
        if any(k in t for k in kws):
            return f
    return "otro"


def kcore_nodes(G, gpart):
    nn = [n for n in G.nodes() if gpart.get(n, 0) != 0]
    H = G.subgraph(nn).copy()
    H.remove_edges_from(nx.selfloop_edges(H))
    if H.number_of_edges() == 0:
        return set()
    cn = nx.core_number(H)
    ks = max(cn.values()) if cn else 0
    return {n for n, c in cn.items() if c >= ks and ks > 0}


def fam_row(period, name, G, gpart):
    n, m = G.number_of_nodes(), G.number_of_edges()
    if m < 5:
        return None
    n_neg = sum(1 for _, _, d in G.edges(data=True) if d["sign"] < 0)
    al = compute_align_T_edges(G, gpart)
    return {
        "period": period, "family": name, "n": n, "m": m,
        "pct_neg": round(n_neg / m, 3),
        "align_T": round(al["align_T"], 3) if al["align_T"] is not None else None,
        "n_assigned": al["n_total"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--restarts", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_parquet(DATA)
    df["family"] = df["topic"].map(fam)

    # --- coverage + muestra ---
    cov = (df["family"].value_counts(normalize=True) * 100).round(1)
    print("=== COBERTURA por familia (% de aristas) ===")
    print(cov.to_string())
    print(f"\nClasificadas (no-otro): {100 - cov.get('otro', 0):.1f}%  (antes: 46%)")

    print("\n=== MUESTRA: top 12 temas crudos por familia (chequeo de calidad) ===")
    for f in ["economico", "valorico", "seguridad", "institucional", "otro"]:
        top = df[df["family"] == f]["topic"].astype(str).str.lower().value_counts().head(12)
        print(f"\n[{f}]  ({(df['family']==f).sum():,} aristas)")
        print("  " + " · ".join(f"{k}({v})" for k, v in top.items()))

    if args.map_only:
        return

    # --- analisis per-familia + estructural ---
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["period"] = (df["date"].dt.year.astype(str) + "-H"
                    + np.where(df["date"].dt.month <= 6, "1", "2"))
    periods = sorted(df["period"].unique())
    if args.limit:
        periods = periods[:args.limit]

    rows = []
    for period in periods:
        dfp = df[df["period"] == period]
        G_full = build_signed_graph(dfp, sign_rule="sum", k_min=3)
        if G_full.number_of_nodes() < 5:
            continue
        A_s, nodes = sparse_adjacency_matrix(G_full)
        res = run_pcd(A_s, nodes, alpha=ALPHA, beta=BETA,
                      n_restarts=args.restarts, max_iter=50, seed=SEED)
        gpart = {res.nodes[i]: int(res.x[i]) for i in range(len(res.nodes))}

        # estructural
        nucleo = kcore_nodes(G_full, gpart)
        neutral = {n for n in G_full.nodes() if gpart.get(n, 0) == 0}
        for nm, S in [("G_entero", set(G_full.nodes())),
                      ("G_nucleo", nucleo), ("G_neutral", neutral)]:
            r = fam_row(period, nm, G_full.subgraph(S).copy(), gpart)
            if r: rows.append(r)

        # familias
        for f in ["economico", "valorico", "seguridad", "institucional"]:
            sub = dfp[dfp["family"] == f][["actor_1", "actor_2", "sign"]]
            if len(sub) < 6:
                continue
            G_f = build_signed_graph(sub, sign_rule="sum", k_min=2)
            r = fam_row(period, f"fam:{f}", G_f, gpart)
            if r: rows.append(r)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "family_experiment.csv", index=False)

    print("\n\n=== PROMEDIOS por familia/subgrafo (sobre periodos) ===")
    agg = out.groupby("family").agg(
        n=("n", "mean"), m=("m", "mean"),
        antagonismo=("pct_neg", "mean"),
        alineacion=("align_T", "mean"),
        periodos=("period", "nunique"),
    ).round(3).sort_values("alineacion", ascending=False)
    print(agg.to_string())
    print(f"\n[OK] -> results/family_experiment.csv ({len(out)} filas)")


if __name__ == "__main__":
    main()
