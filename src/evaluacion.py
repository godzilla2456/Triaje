"""Métricas para comparar la IA contra la prioridad real (RF06)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

NIVELES = [1, 2, 3, 4, 5]


def indicadores(real: np.ndarray, pred: np.ndarray) -> dict:
    """Subtriaje = el sistema asigna un nivel MENOS grave que el real (peligroso).
    Sobretriaje = asigna uno MÁS grave (consume recursos, pero es seguro)."""
    real, pred = np.asarray(real), np.asarray(pred)
    grave = real <= 2
    return {
        "Casos": int(len(real)),
        "Accuracy": accuracy_score(real, pred),
        "F1 macro": f1_score(real, pred, average="macro"),
        "Kappa ponderado": cohen_kappa_score(real, pred, weights="quadratic"),
        "Subtriaje": float((pred > real).mean()),
        "Sobretriaje": float((pred < real).mean()),
        "Graves detectados": float((pred[grave] <= 2).mean()) if grave.any() else float("nan"),
        "Subtriaje en graves": float((pred[grave] > real[grave]).mean()) if grave.any() else float("nan"),
    }


def comparar_sistemas(res: pd.DataFrame, real: np.ndarray) -> pd.DataFrame:
    """res: salida de ModeloTriaje.evaluar_lote. real: KTAS reales (1-5)."""
    real = np.asarray(real)
    auto = ~res["revision_humana"].values
    mayor = np.full(len(real), pd.Series(real).mode()[0])
    filas = {
        "Línea base (siempre la clase más frecuente)": indicadores(real, mayor),
        "Solo modelo": indicadores(real, res["nivel_modelo"].values),
        "Modelo + reglas clínicas": indicadores(real, res["nivel_sistema"].values),
    }
    if auto.any():
        filas["Sistema completo (solo decisiones automáticas)"] = indicadores(real[auto], res["nivel_sistema"].values[auto])
    return pd.DataFrame(filas).T


def matriz(real, pred, normalizar: bool = True) -> np.ndarray:
    return confusion_matrix(real, pred, labels=NIVELES, normalize="true" if normalizar else None)
