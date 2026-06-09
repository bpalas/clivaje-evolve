"""
tests/test_e2e_sample.py
========================
Test de integración end-to-end: corre el pipeline sobre el sample chico
versionado (`data/sample/edgelist_sample.csv`) y verifica que la cadena
datos → grafos → detección produce resultados no triviales.

Es un smoke test (stages 0-1) — rápido y suficiente para detectar roturas de
la cadena (loader, builder, PCD). Los stages 2-4 los cubren los tests
unitarios (p. ej. test_align_t.py).

Correr:  python -m pytest experiments/tests/test_e2e_sample.py
o:       python experiments/tests/test_e2e_sample.py
"""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

# Windows: evitar UnicodeEncodeError al imprimir mensajes con → / acentos
# capturados del subprocess.
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

EXP_ROOT = Path(__file__).resolve().parents[1]    # experiments/
REPO = EXP_ROOT.parent
SAMPLE = REPO / "data" / "sample" / "edgelist_sample.csv"


def _run_detection(out_dir: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, "run.py",
         "--edges", str(SAMPLE),
         "--results-dir", str(out_dir),
         "--stages", "0", "1"],
        cwd=EXP_ROOT, capture_output=True, text=True, timeout=300,
        encoding="utf-8", env=env,
    )


def test_sample_exists():
    assert SAMPLE.exists(), (
        "Falta data/sample/edgelist_sample.csv — generarlo con "
        "`python experiments/scripts/make_sample.py`."
    )


def test_e2e_detection(tmp_path):
    """El pipeline carga el sample, construye snapshots y detecta polarización."""
    r = _run_detection(tmp_path / "res")
    assert r.returncode == 0, f"run.py falló:\n{r.stderr[-2000:]}"

    bench = tmp_path / "res" / "stage1_detection" / "H01_benchmark.csv"
    assert bench.exists(), "no se generó H01_benchmark.csv"

    df = pd.read_csv(bench)
    assert len(df) >= 2, "se esperaban varios snapshots semestrales"
    assert (df["pcd_POL"] > 0).any(), "PCD no detectó polarización en ningún snapshot"
    assert (df["n_nodes"] >= 5).all(), "snapshots demasiado pequeños"


if __name__ == "__main__":
    test_sample_exists()
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_e2e_detection(Path(td))
    print("OK — E2E sobre el sample pasa (datos → grafos → detección).")
