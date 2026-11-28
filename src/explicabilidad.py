"""Explicabilidad por paciente con SHAP.

En vez de explicar cada una de las 5 clases por separado, se explica la probabilidad de
que el caso sea GRAVE (KTAS 1 o 2). Como SHAP es aditivo, esa contribución es la suma
de las contribuciones a las clases 1 y 2. Así cada variable queda como "sube la
prioridad" (valor positivo) o "baja la prioridad" (valor negativo).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from .preprocesamiento import NOMBRES_VARIABLES

ETIQUETAS = NOMBRES_VARIABLES
ETIQUETA_MOTIVO = {
    "cardiaco": "Cardíaco", "cefalea": "Cefalea", "convulsion_sincope_vertigo": "Convulsión / síncope / vértigo",
    "dermatologico": "Dermatológico", "digestivo": "Digestivo (vómitos, diarrea…)",
    "dispositivos_procedimientos": "Dispositivos / procedimientos", "dolor_abdominal": "Dolor abdominal",
    "dolor_musculoesqueletico": "Dolor musculoesquelético", "dolor_toracico": "Dolor torácico",
    "ginecologico": "Ginecológico", "infeccioso_sistemico": "Infeccioso / sistémico (fiebre…)",
    "neurologico": "Neurológico", "ocular": "Ocular", "otorrinolaringologico": "Otorrinolaringológico",
    "psiquiatrico": "Psiquiátrico", "respiratorio": "Respiratorio", "sangrado": "Sangrado",
    "trauma_lesion": "Trauma / lesión", "urinario": "Urinario",
}
SEXO = {1: "Mujer", 2: "Hombre"}
MENTAL = {1: "Alerta", 2: "Responde a la voz", 3: "Responde al dolor", 4: "No responde"}
SI_NO = {0: "No", 1: "Sí"}
TRAUMA = {1: "No", 2: "Sí"}


def valor_legible(var: str, v, nombre_motivo: str | None = None) -> str:
    if var == "Sex": return SEXO.get(int(v), str(v))
    if var == "Mental": return MENTAL.get(int(v), str(v))
    if var == "Pain": return SI_NO.get(int(v), str(v))
    if var == "Injury": return TRAUMA.get(int(v), str(v))
    if var == "Chief_complain": return (nombre_motivo or str(v)).replace("_", " ")
    if var == "Age": return f"{int(v)} años"
    if var == "BT": return f"{float(v):.1f} °C"
    if var == "Saturation": return f"{float(v):.0f} %"
    if var == "HR": return f"{float(v):.0f} lpm"
    if var == "RR": return f"{float(v):.0f} rpm"
    if var in ("SBP", "DBP"): return f"{float(v):.0f} mmHg"
    if var == "NRS_pain": return f"{float(v):.0f}/10"
    return str(v)


class Explicador:
    def __init__(self, rf):
        self.explainer = shap.TreeExplainer(rf)
        ev = np.atleast_1d(self.explainer.expected_value)
        self.base_grave = float(ev[0] + ev[1])  # probabilidad media de "grave" en entrenamiento

    def contribuciones(self, x_escalado: pd.DataFrame) -> np.ndarray:
        """Contribución de cada variable a P(grave) para un paciente (vector de 13)."""
        sv = self.explainer.shap_values(x_escalado, check_additivity=False)
        sv = np.asarray(sv) if not isinstance(sv, list) else np.stack(sv, axis=-1)
        # sv: (n, variables, clases)
        return sv[0, :, 0] + sv[0, :, 1]

    def explicar(self, x_escalado: pd.DataFrame, datos: dict, nombre_motivo: str, top: int = 5) -> dict:
        contrib = self.contribuciones(x_escalado)
        cols = list(x_escalado.columns)
        filas = []
        for c, s in zip(cols, contrib):
            filas.append({"variable": c, "etiqueta": ETIQUETAS[c], "contribucion": float(s),
                          "valor": valor_legible(c, datos[c] if c != "Chief_complain" else None, nombre_motivo)
                          if c != "Chief_complain" else nombre_motivo.replace("_", " ")})
        filas.sort(key=lambda f: -abs(f["contribucion"]))
        sube = [f for f in filas if f["contribucion"] > 0.005][:top]
        baja = [f for f in filas if f["contribucion"] < -0.005][:top]
        return {"todas": filas, "sube": sube, "baja": baja, "base_grave": self.base_grave,
                "prob_grave": self.base_grave + float(contrib.sum())}


def texto_explicacion(exp: dict) -> str:
    def lista(fs):
        return ", ".join(f"{f['etiqueta'].lower()} ({f['valor']})" for f in fs)
    partes = []
    if exp["sube"]:
        partes.append("**Aumentan la prioridad:** " + lista(exp["sube"]) + ".")
    if exp["baja"]:
        partes.append("**Reducen la prioridad:** " + lista(exp["baja"]) + ".")
    if not partes:
        partes.append("Ninguna variable influyó de forma notable en la probabilidad de gravedad.")
    return "\n\n".join(partes)
