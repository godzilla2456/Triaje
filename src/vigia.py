"""Vigía de la cola: reevaluación a tiempo, plazos ajustados por riesgo y política de atención.

Supuestos (sintéticos, a validar con personal clínico): intervalos de reevaluación tipo CTAS; el plazo de
espera se acorta según la probabilidad de que el paciente sea más grave de lo asignado.
La autonomía es asimétrica: el sistema puede SUBIR un nivel de forma provisional, nunca bajarlo solo.
"""
from __future__ import annotations

from datetime import datetime

from .cola import NOMBRE_NIVEL, TIEMPO_OBJETIVO_MIN

INTERVALO_REEVALUACION_MIN = {1: 0, 2: 15, 3: 30, 4: 60, 5: 120}
MAX_ALERTAS = 2
ENFRIAMIENTO_MIN = 10        # no se repite la misma alerta antes de este tiempo
RECORTE_MAX = 0.5            # el plazo nunca se acorta más de la mitad


def p_subtriaje(probabilidades: list[float] | None, nivel: int) -> float:
    """Probabilidad de que el paciente sea realmente más grave que `nivel`."""
    if not probabilidades:
        return 0.0
    return float(sum(probabilidades[: max(0, nivel - 1)]))


def plazo_efectivo(nivel: int, probabilidades: list[float] | None = None) -> float:
    base = TIEMPO_OBJETIVO_MIN[nivel]
    return base * (1.0 - min(RECORTE_MAX, p_subtriaje(probabilidades, nivel)))


def decision_autonomia(nivel_actual: int, nivel_nuevo: int) -> str:
    """'aplicar_provisional' si el nuevo nivel es más grave (hasta que el personal acepte o rechace);
    'solo_informar' si es menos grave (el sistema nunca baja un nivel por sí solo); 'sin_cambio'."""
    if nivel_nuevo < nivel_actual:
        return "aplicar_provisional"
    return "solo_informar" if nivel_nuevo > nivel_actual else "sin_cambio"


def alertas(cola: list[dict], ahora: datetime, vistas: dict | None = None) -> list[dict]:
    """cola: salida de ordenar_cola (con 'ultima_eval' opcional). Devuelve como máximo MAX_ALERTAS, las más
    importantes, saltando las ya avisadas hace menos de ENFRIAMIENTO_MIN (`vistas`: {clave: datetime})."""
    vistas = vistas if vistas is not None else {}
    cand = []
    for p in cola:
        n, cod = p["nivel"], p.get("nombre") or p.get("codigo") or str(p.get("id", ""))
        if p.get("propuesta_pendiente"):
            cand.append((0, f"prop-{cod}", f"{cod}: el sistema propone subir a KTAS {p['propuesta_pendiente']}. Confirme o rechace."))
        if p["estado"] == "vencido" and n > 1:
            cand.append((1, f"venc-{cod}", f"{cod}: superó su tiempo objetivo (KTAS {n})."))
        elif p["estado"] == "por vencer":
            cand.append((3, f"pv-{cod}", f"{cod}: está por vencer su tiempo (KTAS {n})."))
        iv = INTERVALO_REEVALUACION_MIN[n]
        ult = p.get("minutos_desde_eval", p["espera_min"])
        if n > 1 and ult >= iv and p["estado"] != "vencido":
            cand.append((2, f"reev-{cod}", f"{cod}: toca volver a medir signos (cada {iv} min en KTAS {n})."))
    cand.sort(key=lambda c: c[0])
    out = []
    for prio, clave, texto in cand:
        ult = vistas.get(clave)
        if ult is not None and (ahora - ult).total_seconds() / 60 < ENFRIAMIENTO_MIN:
            continue
        out.append({"prioridad": prio, "clave": clave, "texto": texto})
        if len(out) == MAX_ALERTAS:
            break
    for a in out:
        vistas[a["clave"]] = ahora
    return out
