"""Auditoría de equidad por subgrupo (sexo y edad) del sistema completo (modelo + reglas + costos).

Uso:  python -m src.auditoria --datos ruta/dataset_7129_sintetico_v2.xlsx
Usa el mismo conjunto de PRUEBA de calibrar.py (partición 70/15/15, semilla 42) y escribe docs/auditoria_subgrupos.json.
Reporta, por grupo: n, exactitud, subtriaje en graves (KTAS 1-2) y sobretriaje. Sirve para detectar disparidades; con
subgrupos pequeños los intervalos son amplios, por lo que se informa el tamaño de cada grupo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from src.calibrar import particiones                 # noqa: E402
from src.decision import decidir                      # noqa: E402
from src.modelo import ModeloTriaje                   # noqa: E402


def _fila(y, niv):
    g = y <= 2
    return {"n": int(len(y)), "graves": int(g.sum()), "accuracy": float((niv == y).mean()),
            "subtriaje_graves": float((niv[g] > y[g]).mean()) if g.any() else None,
            "sobretriaje": float((niv < y).mean())}


def principal(ruta_datos: Path, salida: Path = RAIZ) -> dict:
    _, _, _, X_te, y_te = particiones(ruta_datos)
    m = ModeloTriaje()
    X_te = X_te.reset_index(drop=True)
    niv = decidir(m.distribucion_lote(X_te)["p_sistema"], m.costos)
    out = {"global": _fila(y_te, niv), "versiones": m.versiones, "por_sexo": {}, "por_edad": {}}
    for s, nombre in ((1, "mujer"), (2, "hombre")):
        k = (X_te["Sex"] == s).to_numpy()
        out["por_sexo"][nombre] = _fila(y_te[k], niv[k])
    for lo, hi, nombre in ((0, 40, "<40"), (40, 65, "40-64"), (65, 130, ">=65")):
        k = ((X_te["Age"] >= lo) & (X_te["Age"] < hi)).to_numpy()
        out["por_edad"][nombre] = _fila(y_te[k], niv[k])
    (salida / "docs" / "auditoria_subgrupos.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, required=True)
    print(json.dumps(principal(ap.parse_args().datos), indent=2, ensure_ascii=False))
