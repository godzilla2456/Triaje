"""Verificador de consistencia: detecta combinaciones de datos que no cuadran entre sí.

No cambia el nivel. Señala qué dato conviene confirmar (puede ser un error de digitación o un hallazgo real).
Solo lee los datos que existen: un dato no medido nunca genera una contradicción.
"""
from __future__ import annotations

import numpy as np


def _v(d, k):
    x = d.get(k)
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def verificar(datos: dict) -> list[dict]:
    """Devuelve [{"codigo", "mensaje", "confirmar"}]: `confirmar` es el dato a revisar."""
    out = []
    sbp, dbp, hr, rr, bt, sat = (_v(datos, k) for k in ("SBP", "DBP", "HR", "RR", "BT", "Saturation"))
    mental, pain, nrs = datos.get("Mental"), datos.get("Pain"), _v(datos, "NRS_pain")
    motivo = datos.get("Chief_complain")
    if hr is not None and sbp is not None and sbp > 0 and hr / sbp >= 1.0:
        out.append({"codigo": "indice_shock", "confirmar": "SBP",
                    "mensaje": f"Pulso mayor o igual que la presión sistólica (índice de shock {hr / sbp:.1f}): confirme presión y pulso."})
    if mental == 1 and sat is not None and sat < 85:
        out.append({"codigo": "alerta_con_hipoxia_extrema", "confirmar": "Saturation",
                    "mensaje": "Paciente alerta con saturación < 85 %: confirme que el sensor esté bien colocado."})
    if mental == 4 and sbp is not None and sbp >= 110 and hr is not None and 60 <= hr <= 100 and rr is not None and 12 <= rr <= 20:
        out.append({"codigo": "sin_respuesta_signos_normales", "confirmar": "Mental",
                    "mensaje": "Sin respuesta pero con signos vitales normales: confirme el estado mental."})
    if pain == 0 and nrs not in (None, 0):
        out.append({"codigo": "dolor_incoherente", "confirmar": "Pain",
                    "mensaje": "Se indicó «sin dolor» pero hay una intensidad de dolor mayor que 0."})
    if pain == 1 and nrs == 0:
        out.append({"codigo": "dolor_sin_intensidad", "confirmar": "NRS_pain",
                    "mensaje": "Se indicó dolor pero la intensidad es 0."})
    if motivo == "infeccioso_sistemico" and bt is not None and bt < 36.5 and hr is not None and hr < 90:
        out.append({"codigo": "fiebre_sin_fiebre", "confirmar": "BT",
                    "mensaje": "Motivo infeccioso/sistémico con temperatura y pulso normales: confirme la temperatura."})
    if motivo == "respiratorio" and sat is not None and sat >= 98 and rr is not None and rr <= 18:
        out.append({"codigo": "respiratorio_sin_signos", "confirmar": "Chief_complain",
                    "mensaje": "Motivo respiratorio con saturación y frecuencia respiratoria normales: confirme el motivo."})
    if bt is not None and bt >= 39.0 and hr is not None and hr < 60:
        out.append({"codigo": "fiebre_con_bradicardia", "confirmar": "HR",
                    "mensaje": "Fiebre alta con pulso bajo: confirme la frecuencia cardíaca."})
    return out
