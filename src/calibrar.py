"""Calibración del núcleo de decisión (sin reentrenar el Random Forest).

Uso:  python -m src.calibrar --datos ruta/dataset_7129_sintetico_v2.xlsx

Con la MISMA partición 70/15/15 (semilla 42) del entrenamiento:
  * VALIDACIÓN (15 %): elige el estimador (Random Forest o Random Forest + red neuronal), elige los costos de la
    decisión y calibra los cuantiles de la predicción conforme (por grupo de datos faltantes).
  * PRUEBA (15 %): solo se usa al final para medir (cobertura, errores, robustez ante datos faltantes, valor de la información).
Escribe models/calibracion.json, models/referencia.npz y models/metricas_nucleo.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from src.decision import conjunto_plausible, decidir, grupo_faltantes, matriz_costos       # noqa: E402
from src.entrenar import SEMILLA                                                            # noqa: E402
from src.modelo import ModeloTriaje, aplicar_reglas                                         # noqa: E402
from src.preprocesamiento import COLUMNAS_MODELO, NUMERICAS, OBJETIVO, SIGNOS_VITALES, limpiar_dataset   # noqa: E402

ALFA = 0.05
BASE_SUBTRIAJE = {1: 20.0, 2: 10.0, 3: 4.0, 4: 2.0, 5: 1.0}


def particiones(ruta: Path):
    df, _ = limpiar_dataset(pd.read_excel(ruta, sheet_name="Dataset_7129"))
    X, y = df[COLUMNAS_MODELO], df[OBJETIVO]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEMILLA)
    X_te, X_va, y_te, y_va = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEMILLA)
    return X_tr, X_va, y_va.to_numpy(), X_te, y_te.to_numpy()


def enmascarar(X: pd.DataFrame, n_faltantes: int | tuple, rng) -> pd.DataFrame:
    """Borra al azar `n_faltantes` signos vitales por fila (entero, o rango (mín, máx))."""
    X = X.copy().reset_index(drop=True)
    for i in range(len(X)):
        n = n_faltantes if isinstance(n_faltantes, int) else int(rng.integers(n_faltantes[0], n_faltantes[1] + 1))
        for c in rng.choice(SIGNOS_VITALES, size=n, replace=False):
            X.loc[i, c] = np.nan
    return X


def metricas_decision(y, niveles) -> dict:
    graves = y <= 2
    return {"accuracy": float((niveles == y).mean()), "subtriaje": float((niveles > y).mean()),
            "sobretriaje": float((niveles < y).mean()),
            "graves_detectados": float((niveles[graves] <= 2).mean()),
            "subtriaje_en_graves": float((niveles[graves] > y[graves]).mean())}


def cuantil_conforme(scores: np.ndarray, alfa: float = ALFA) -> float:
    n = len(scores)
    nivel = min(1.0, np.ceil((n + 1) * (1 - alfa)) / n)
    return float(np.quantile(scores, nivel, method="higher"))


def principal(ruta_datos: Path, salida: Path = RAIZ) -> dict:
    X_tr, X_va, y_va, X_te, y_te = particiones(ruta_datos)
    rng = np.random.default_rng(7)

    # --- referencia: pacientes de ENTRENAMIENTO para completar lo que falta --------------------
    ref = X_tr.copy()
    np.savez_compressed(salida / "models" / "referencia.npz",
                        columnas=np.array([c for c in COLUMNAS_MODELO if c != "Chief_complain"]),
                        valores=ref[[c for c in COLUMNAS_MODELO if c != "Chief_complain"]].to_numpy(float),
                        motivo=np.array(ref["Chief_complain"].astype(str).tolist(), dtype="U"))

    # --- 1) estimador: ¿Random Forest solo o + red neuronal? (log-verosimilitud en validación) ------
    cand = {}
    for nombre, usar in (("rf", False), ("rf+mlp", True)):
        m = ModeloTriaje(usar_red=usar)
        if usar and m.red is None:
            continue
        d = m.distribucion_lote(X_va)
        p = np.clip(d["p_modelo"], 1e-6, 1)
        cand[nombre] = {"nll": float(-np.log(p[np.arange(len(y_va)), y_va - 1]).mean()),
                        "brier": float(((p - np.eye(5)[y_va - 1]) ** 2).sum(1).mean())}
    estimador = min(cand, key=lambda k: cand[k]["nll"])
    modelo = ModeloTriaje(usar_red=(estimador == "rf+mlp"))

    # --- 2) costos: factor sobre los pesos base; se elige con VALIDACIÓN -----------------------
    d_va = modelo.distribucion_lote(X_va)
    d_va_m = modelo.distribucion_lote(enmascarar(X_va, (1, 2), rng))      # validación con 1-2 signos vitales borrados
    sensibilidad = {}
    for f in (0.25, 0.5, 1.0, 2.0, 4.0):
        pesos = {k: v * f for k, v in BASE_SUBTRIAJE.items()}
        C_f = matriz_costos(pesos)
        sensibilidad[str(f)] = {"datos_completos": metricas_decision(y_va, decidir(d_va["p_sistema"], C_f)),
                                "faltan_1_o_2": metricas_decision(y_va, decidir(d_va_m["p_sistema"], C_f))}
    # criterio: el menor sobretriaje (con 1-2 datos faltantes) que deje el subtriaje de los graves en <= 1 %
    validos = [f for f, m in sensibilidad.items() if m["faltan_1_o_2"]["subtriaje_en_graves"] <= 0.01]
    factor = (min(validos, key=lambda f: sensibilidad[f]["faltan_1_o_2"]["sobretriaje"]) if validos
              else max(sensibilidad, key=float))
    pesos = {k: v * float(factor) for k, v in BASE_SUBTRIAJE.items()}
    C = matriz_costos(pesos)

    # --- 3) predicción conforme por grupo de datos faltantes (calibrada con VALIDACIÓN) -----------
    q = {}
    for grupo, n_f in (("0", 0), ("1-2", (1, 2)), ("3+", (3, 6))):
        Xg = X_va if n_f == 0 else enmascarar(X_va, n_f, rng)
        p = modelo.distribucion_lote(Xg)["p_sistema"]
        q[grupo] = cuantil_conforme(1.0 - p[np.arange(len(y_va)), y_va - 1])

    cal = {"alfa": ALFA, "estimador": estimador, "peso_subtriaje": pesos, "peso_sobretriaje": 1.0,
           "factor_costos": float(factor), "q": q, "n_calibracion": int(len(y_va)), "k_vecinos": modelo.k}
    (salida / "models" / "calibracion.json").write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")
    modelo = ModeloTriaje(usar_red=(estimador == "rf+mlp"))       # recarga con la calibración

    # --- 4) PRUEBA: decisión, cobertura y robustez ante datos faltantes -------------------------------
    pruebas = {}
    for etiqueta, n_f in (("0", 0), ("1", 1), ("2", 2), ("3", 3), ("6", 6)):
        Xg = X_te.reset_index(drop=True) if n_f == 0 else enmascarar(X_te, n_f, rng)
        d = modelo.distribucion_lote(Xg)
        niv = decidir(d["p_sistema"], modelo.costos)
        conj = [conjunto_plausible(d["p_sistema"][i], modelo._q(n_f), int(niv[i])) for i in range(len(y_te))]
        fila = metricas_decision(y_te, niv)
        fila["cobertura"] = float(np.mean([y_te[i] in c for i, c in enumerate(conj)]))
        fila["tamano_conjunto"] = float(np.mean([len(c) for c in conj]))
        fila["conjunto_un_solo_nivel"] = float(np.mean([len(c) == 1 for c in conj]))
        pruebas[etiqueta] = fila
    # baseline: el sistema anterior (Random Forest + reglas, nivel más probable), solo datos completos
    d0 = modelo.distribucion_lote(X_te)
    base = np.minimum(d0["p_modelo"].argmax(1) + 1, d0["nivel_reglas"])
    pruebas["referencia_rf_reglas_argmax"] = metricas_decision(y_te, base)

    # --- 5) valor de la información: ¿medir primero lo que el sistema sugiere ayuda más que lo demás? ---
    Xm = enmascarar(X_te, 2, rng)
    y = y_te
    costo_real = lambda niv: float(np.mean(C[y - 1, niv - 1]))
    sugerido, otro, mejor_azar = [], [], []
    for i in range(len(Xm)):
        faltan = [c for c in SIGNOS_VITALES if pd.isna(Xm.iloc[i][c])]
        sugerido.append(None); otro.append(None)
        r = modelo.evaluar(Xm.iloc[i].to_dict())
        if len(r.voi) == 2:
            sugerido[-1], otro[-1] = r.voi[0]["variable"], r.voi[1]["variable"]
    idx = [i for i, s in enumerate(sugerido) if s]
    def con_valor(variables):
        X2 = Xm.iloc[idx].copy().reset_index(drop=True)
        for j, i in enumerate(idx):
            for c in SIGNOS_VITALES:
                if pd.isna(Xm.iloc[i][c]) and c == variables[i]:
                    X2.loc[j, c] = X_te.iloc[i][c]
        d = modelo.distribucion_lote(X2)
        niv = decidir(d["p_sistema"], modelo.costos)
        ys = y_te[idx]
        return {"costo_real_medio": float(np.mean(C[ys - 1, niv - 1])), "accuracy": float((niv == ys).mean()),
                "tamano_conjunto": float(np.mean([len(conjunto_plausible(d["p_sistema"][j], modelo._q(1), int(niv[j]))) for j in range(len(idx))]))}
    ya = {"sin_medir_nada": None}
    X0 = Xm.iloc[idx].reset_index(drop=True)
    d = modelo.distribucion_lote(X0); niv0 = decidir(d["p_sistema"], modelo.costos); ys = y_te[idx]
    voi = {"casos": len(idx),
           "sin_medir_nada": {"costo_real_medio": float(np.mean(C[ys - 1, niv0 - 1])), "accuracy": float((niv0 == ys).mean()),
                              "tamano_conjunto": float(np.mean([len(conjunto_plausible(d["p_sistema"][j], modelo._q(2), int(niv0[j]))) for j in range(len(idx))]))},
           "midiendo_lo_sugerido": con_valor(sugerido),
           "midiendo_lo_otro": con_valor(otro)}

    out = {"alfa": ALFA, "estimador": {"elegido": estimador, "candidatos": cand},
           "factor_costos": float(factor), "sensibilidad_costos_validacion": sensibilidad,
           "q": q, "prueba_por_signos_vitales_faltantes": pruebas, "valor_informacion_2_faltantes": voi,
           "casos_prueba": int(len(y_te)), "casos_validacion": int(len(y_va))}
    (salida / "models" / "metricas_nucleo.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, required=True)
    print(json.dumps(principal(ap.parse_args().datos), indent=2, ensure_ascii=False))
