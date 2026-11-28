"""Detección de casos atípicos (aprendizaje NO supervisado): Isolation Forest sobre los datos de ingreso.

Qué hace: aprende, SIN usar el nivel KTAS, cómo es un ingreso "habitual" en los datos de entrenamiento y marca los
que se alejan mucho (p. ej. presión 34/31 con frecuencia respiratoria 45). Un caso atípico está lejos de lo que
el modelo supervisado vio al entrenar, así que sus probabilidades son menos confiables.

Cómo se usa (autonomía asimétrica): es solo información de trazabilidad. NO cambia el nivel, no se muestra al
personal en la vista de producción y se guarda en el registro (`evaluaciones.extra.atipico`) y en la vista técnica.

Entrenamiento (sin el Excel; usa models/referencia.npz, los mismos pacientes que el modelo):
    python -m src.anomalias
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

RAIZ = Path(__file__).resolve().parents[1]
VERSION_DETECTOR = "1.0 (2026-11-27)"
VARIABLES = ["Age", "SBP", "DBP", "HR", "RR", "BT", "Saturation", "NRS_pain", "Mental"]
ETIQUETAS = {"Age": "edad", "SBP": "PAS", "DBP": "PAD", "HR": "FC", "RR": "FR", "BT": "temperatura",
             "Saturation": "SpO₂", "NRS_pain": "intensidad del dolor", "Mental": "estado mental"}
PERCENTIL = 2.0          # se marca como atípico el 2 % más raro de los datos de entrenamiento
SEMILLA = 42


class DetectorAtipicos:
    def __init__(self, bosque: IsolationForest, umbral: float, medianas: dict, escala: dict):
        self.bosque, self.umbral, self.medianas, self.escala = bosque, umbral, medianas, escala

    @classmethod
    def entrenar(cls, df: pd.DataFrame, percentil: float = PERCENTIL) -> "DetectorAtipicos":
        X = df[VARIABLES].astype(float)
        med = X.median().to_dict()
        esc = {c: float((X[c].quantile(.75) - X[c].quantile(.25)) / 1.349) or float(X[c].std() or 1.0) for c in VARIABLES}
        bosque = IsolationForest(n_estimators=300, random_state=SEMILLA, n_jobs=1).fit(X.fillna(pd.Series(med)).to_numpy())
        pun = bosque.score_samples(X.fillna(pd.Series(med)).to_numpy())
        return cls(bosque, float(np.percentile(pun, percentil)), med, esc)

    # ---------------------------------------------------------------------------------------------
    def _vector(self, datos: dict) -> tuple[np.ndarray, list[str]]:
        """Lo no medido se reemplaza por la mediana: que falte un dato no hace atípico a un paciente."""
        x, observadas = [], []
        for c in VARIABLES:
            v = datos.get(c)
            if v is None or pd.isna(v):
                x.append(self.medianas[c])
            else:
                x.append(float(v)); observadas.append(c)
        return np.asarray(x, dtype=float), observadas

    def puntuacion(self, datos: dict) -> float:
        """score_samples de Isolation Forest: más bajo = más raro."""
        return float(self.bosque.score_samples(self._vector(datos)[0][None, :])[0])

    def evaluar(self, datos: dict) -> dict:
        x, obs = self._vector(datos)
        p = float(self.bosque.score_samples(x[None, :])[0])
        z = {c: abs(x[i] - self.medianas[c]) / (self.escala[c] + 1e-9) for i, c in enumerate(VARIABLES) if c in obs}
        atipico = bool(p < self.umbral)
        raras = [ETIQUETAS[c] for c, v in sorted(z.items(), key=lambda kv: -kv[1]) if v >= 3][:3] if atipico else []
        return {"atipico": atipico, "puntuacion": round(p, 3), "umbral": round(self.umbral, 3), "variables": raras}

    def guardar(self, ruta: Path) -> None:
        joblib.dump({"bosque": self.bosque, "umbral": self.umbral, "medianas": self.medianas, "escala": self.escala,
                     "version": VERSION_DETECTOR}, ruta)

    @classmethod
    def cargar(cls, ruta: Path) -> "DetectorAtipicos":
        z = joblib.load(ruta)
        return cls(z["bosque"], z["umbral"], z["medianas"], z["escala"])


def principal(directorio: Path = RAIZ / "models") -> dict:
    z = np.load(directorio / "referencia.npz", allow_pickle=False)
    df = pd.DataFrame(z["valores"], columns=[str(c) for c in z["columnas"]])
    det = DetectorAtipicos.entrenar(df)
    det.guardar(directorio / "detector_atipicos.joblib")
    marcados = np.array([det.evaluar(r)["atipico"] for r in df[VARIABLES].to_dict("records")])
    info = {"version": VERSION_DETECTOR, "n_entrenamiento": int(len(df)), "percentil": PERCENTIL, "umbral": round(det.umbral, 4),
            "pct_marcado_en_entrenamiento": round(float(marcados.mean()) * 100, 2)}
    (directorio / "metricas_atipicos.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    print(principal())
