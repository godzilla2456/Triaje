"""Reglas clínicas de seguridad (el «piso» de gravedad).

Se aplican sobre los valores ORIGINALES del paciente (sin normalizar). El nivel final nunca es menos grave que
el que exige una regla. Cada umbral lleva su fuente en FUENTES (ver también docs/REGLAS_FUENTES.md).

Fuentes usadas:
  [KTAS]  Escala Coreana de Triaje y Agudeza, criterios de primer orden. Citada por Kim SW et al., Yonsei Med J 2022;63(3):272-281.
  [CTAS]  Escala Canadiense de Triaje y Agudeza, modificadores de primer orden (Prehospital CTAS Field Reference Guide, Ontario).
  [NEWS2] National Early Warning Score 2, Royal College of Physicians (2017): valores que puntúan 3 (máxima alarma).
  [SIRS]  Criterios de SIRS usados por KTAS/CTAS: FC > 90, FR > 20, T > 38 o < 36 (el recuento de leucocitos no se mide en triaje).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VERSION_REGLAS = "2.0 (2026-11-25)"
NIVEL_SIN_REGLA = 5   # ninguna regla activada

UMBRALES = {
    "saturacion_nivel1": 90,    # SpO2 < 90 %  -> nivel 1   [KTAS][CTAS]
    "saturacion_nivel2": 92,    # SpO2 < 92 %  -> nivel 2   [KTAS][CTAS]
    "pas_critica": 90,          # PAS <= 90    -> nivel 2   [NEWS2]
    "fc_alta": 130, "fc_baja": 40,       # FC > 130 (>= 131) o <= 40 -> nivel 2 [NEWS2]
    "fr_alta": 25, "fr_baja": 8,         # FR >= 25 o <= 8 -> nivel 2 [NEWS2]
    "fiebre": 38.5,             # T >= 38.5 °C junto con FC > 90 y FR > 20 (3 criterios de SIRS) -> nivel 2 [KTAS][CTAS][SIRS]
    "sirs_fc": 90, "sirs_fr": 20,
}

# Cada regla: nivel exigido y respaldo. Esta tabla alimenta la documentación y la vista técnica.
FUENTES = {
    "no responde": {"nivel": 1, "criterio": "Estado mental: no responde (GCS 3-8)",
                    "fuente": "KTAS (respuesta solo al dolor o GCS 3-8 = nivel 1); CTAS (GCS 3-9 = nivel 1)"},
    "responde solo al dolor": {"nivel": 1, "criterio": "Estado mental: responde solo al dolor",
                               "fuente": "KTAS: respuesta al dolor = nivel 1 (Kim et al. 2022)"},
    "saturación < 90 %": {"nivel": 1, "criterio": "SpO2 < 90 %", "fuente": "KTAS y CTAS: dificultad respiratoria grave, SpO2 < 90 % = nivel 1"},
    "saturación < 92 %": {"nivel": 2, "criterio": "SpO2 < 92 %", "fuente": "KTAS y CTAS: dificultad respiratoria moderada, SpO2 < 92 % = nivel 2"},
    "hipotensión (PAS ≤ 90)": {"nivel": 2, "criterio": "PAS ≤ 90 mmHg",
                               "fuente": "NEWS2 (puntuación máxima). KTAS/CTAS: «hipotensión» sin cifra"},
    "frecuencia cardíaca crítica": {"nivel": 2, "criterio": "FC > 130 o ≤ 40 lpm", "fuente": "NEWS2 (pulso ≥ 131 o ≤ 40, puntuación máxima)"},
    "frecuencia respiratoria crítica": {"nivel": 2, "criterio": "FR ≥ 25 o ≤ 8 rpm", "fuente": "NEWS2 (FR ≥ 25 o ≤ 8, puntuación máxima)"},
    "fiebre con signos de SIRS": {"nivel": 2, "criterio": "T ≥ 38.5 °C con FC > 90 y FR > 20",
                                  "fuente": "KTAS y CTAS: fiebre con ≥ 3 criterios de SIRS (o aspecto séptico) = nivel 2"},
}


def _valor(p, clave):
    """Valor numérico del paciente o None si no se midió."""
    v = p.get(clave) if hasattr(p, "get") else p[clave]
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def regla_nivel(p) -> tuple[int, list[str]]:
    """Devuelve (nivel exigido por las reglas, motivos). 5 = ninguna regla activada.

    Una regla solo se evalúa si el dato correspondiente se midió: un signo vital faltante no activa ni descarta nada.
    """
    u = UMBRALES
    nivel, motivos = NIVEL_SIN_REGLA, []

    def activar(n, motivo):
        nonlocal nivel
        nivel = min(nivel, n); motivos.append(motivo)

    sat, sbp, hr, rr, bt = (_valor(p, k) for k in ("Saturation", "SBP", "HR", "RR", "BT"))
    if p["Mental"] == 4:
        activar(1, "no responde")
    if p["Mental"] == 3:
        activar(1, "responde solo al dolor")
    if sat is not None and sat < u["saturacion_nivel1"]:
        activar(1, "saturación < 90 %")
    elif sat is not None and sat < u["saturacion_nivel2"]:
        activar(2, "saturación < 92 %")
    if sbp is not None and sbp <= u["pas_critica"]:
        activar(2, "hipotensión (PAS ≤ 90)")
    if hr is not None and (hr > u["fc_alta"] or hr <= u["fc_baja"]):
        activar(2, "frecuencia cardíaca crítica")
    if rr is not None and (rr >= u["fr_alta"] or rr <= u["fr_baja"]):
        activar(2, "frecuencia respiratoria crítica")
    if bt is not None and hr is not None and rr is not None and bt >= u["fiebre"] and hr > u["sirs_fc"] and rr > u["sirs_fr"]:
        activar(2, "fiebre con signos de SIRS")
    return nivel, motivos


def regla_nivel_lote(df: pd.DataFrame) -> np.ndarray:
    """Versión vectorizada de regla_nivel (misma lógica) para evaluar muchos casos a la vez."""
    u = UMBRALES
    nivel = np.full(len(df), NIVEL_SIN_REGLA)
    grave2 = (
        (df["Saturation"] < u["saturacion_nivel2"]) | (df["SBP"] <= u["pas_critica"])
        | (df["HR"] > u["fc_alta"]) | (df["HR"] <= u["fc_baja"])
        | (df["RR"] >= u["fr_alta"]) | (df["RR"] <= u["fr_baja"])
        | ((df["BT"] >= u["fiebre"]) & (df["HR"] > u["sirs_fc"]) & (df["RR"] > u["sirs_fr"]))
    ).to_numpy()
    nivel[grave2] = 2
    grave1 = ((df["Mental"] >= 3) | (df["Saturation"] < u["saturacion_nivel1"])).to_numpy()
    nivel[grave1] = 1
    return nivel
