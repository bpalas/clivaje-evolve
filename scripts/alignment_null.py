"""
scripts/alignment_null.py
=========================
Null model de la alineacion (¿0.8 >> azar?) — la columna cuantitativa del hallazgo
reinforcing. Para cada periodo y cada subgrafo (entero, nucleo, y las familias),
permuta los signos del subgrafo (preservando topologia y particion global) y compara
el Align_T observado contra la distribucion nula.

  H0: los signos del subgrafo no respetan el eje global mas que el azar (Align_T ~ 0.5).
  Reinforcing confirmado si Align_T_obs >> null para TODAS las familias.

Salida: results/alignment_null.csv + resumen agregado (z de Stouffer por subgrafo).
Uso:  python scripts/alignment_null.py [--limit N] [--B 1000] [--restarts 8]
"""
from __future__ import annotations
import sys, argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))   # para importar family_experiment

from graph.builder     import build_signed_graph, sparse_adjacency_matrix
from detectors.pcd     import run_pcd
from family_experiment import fam, kcore_nodes   # reusar mapeo de familias

DATA = ROOT / "results" / "stage0_with_macrotopics.parquet"
ALPHA, BETA, SEED = 1.0, 0.01, 42


def null_align(G, gpart, rng, B=1000):
    """Align_T observado + null por permutacion de signos (sobre aristas asignables)."""
    edges = list(G.edges(data=True))
    if len(edges) < 5:
        return None
    s = np.array([d["sign"] for _, _, d in edges], dtype=float)
    t = np.array([gpart.get(u, 0) * gpart.get(v, 0) for u, v, _ in edges], dtype=float)
    asg = t != 0
    if asg.sum() < 5:
        return None
    s_a, t_a = s[asg], t[asg]
    obs = float(((s_a * t_a) == 1).mean())
    null = np.empty(B)
    for b in range(B):
        null[b] = ((rng.permutation(s_a) * t_a) == 1).mean()
    mu, sd = float(null.mean()), float(null.std(ddof=1))
    z = (obs - mu) / sd if sd > 0 else np.inf
    p = (1 + int((null >= obs).sum())) / (B + 1)
    return dict(obs=round(obs, 3), null_mean=round(mu, 3), null_std=round(sd, 4),
                z=round(z, 2), p=p, n_asg=int(asg.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--restarts", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_parquet(DATA)
    df["family"] = df["topic"].map(fam)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["period"] = (df["date"].dt.year.astype(str) + "-H"
                    + np.where(df["date"].dt.month <= 6, "1", "2"))
    periods = sorted(df["period"].unique())
    if args.limit:
        periods = periods[:args.limit]

    rng = np.random.default_rng(SEED)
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

        subs = {"G_entero": G_full,
                "G_nucleo": G_full.subgraph(kcore_nodes(G_full, gpart)).copy()}
        for f in ["economico", "valorico", "seguridad", "institucional"]:
            sub = dfp[dfp["family"] == f][["actor_1", "actor_2", "sign"]]
            if len(sub) >= 6:
                subs[f"fam:{f}"] = build_signed_graph(sub, sign_rule="sum", k_min=2)

        for name, G in subs.items():
            r = null_align(G, gpart, rng, B=args.B)
            if r:
                r.update(period=period, subgraph=name)
                rows.append(r)
        print(f"  {period}: ok")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "alignment_null.csv", index=False)

    # --- agregado: z de Stouffer por subgrafo (combina los z por periodo) ---
    print("\n=== NULL DE ALINEACION — agregado por subgrafo ===")
    print(f"{'subgrafo':16s} {'obs':>6s} {'null':>6s} {'z_medio':>8s} "
          f"{'z_Stouffer':>11s} {'sig(p<.05)':>11s}  periodos")
    for name, g in out.groupby("subgraph"):
        zf = g["z"].replace([np.inf, -np.inf], np.nan).dropna()
        stouffer = zf.sum() / np.sqrt(len(zf)) if len(zf) else np.nan
        sig = int((g["p"] < 0.05).sum())
        print(f"{name:16s} {g['obs'].mean():6.3f} {g['null_mean'].mean():6.3f} "
              f"{zf.mean():8.2f} {stouffer:11.1f} {sig:>6d}/{len(g):<4d}  {g['period'].nunique()}")
    print("\n[OK] -> results/alignment_null.csv")


if __name__ == "__main__":
    main()
