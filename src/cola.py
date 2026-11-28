"""Prioridad dinámica de la cola de atención.

Cada nivel KTAS tiene un tiempo objetivo máximo de espera. La "hora límite" de un
paciente es su hora de llegada + el tiempo objetivo de su nivel actual. A medida que
pasa el tiempo, quien está más cerca de su hora límite sube en la cola.

Regla de seguridad: los niveles 1 y 2 nunca son superados por niveles menos graves.
Entre los niveles 3 a 5 manda la hora límite más próxima (quien lleva más tiempo
relativo a su objetivo pasa primero).
"""
from __future__ import annotations

from datetime import datetime, timedelta

TIEMPO_OBJETIVO_MIN = {1: 0, 2: 15, 3: 30, 4: 60, 5: 120}
NOMBRE_NIVEL = {1: "Inmediato", 2: "Emergencia", 3: "Urgente", 4: "Menos urgente", 5: "No urgente"}
FRACCION_POR_VENCER = 0.75  # a partir del 75 % del tiempo objetivo se marca "por vencer"


def plazo_efectivo(nivel, probabilidades=None):
    from .vigia import plazo_efectivo as _pe
    return _pe(nivel, probabilidades)


def estado_espera(nivel: int, espera_min: float) -> str:
    objetivo = TIEMPO_OBJETIVO_MIN[nivel]
    if nivel == 1:
        return "inmediato"
    if espera_min >= objetivo:
        return "vencido"
    if espera_min >= FRACCION_POR_VENCER * objetivo:
        return "por vencer"
    return "en tiempo"


def _clave(p: dict) -> tuple:
    nivel = p["nivel"]
    grupo = 0 if nivel == 1 else 1 if nivel == 2 else 2
    return (grupo, p["restante_min"], nivel, p["llegada"])


def ordenar_cola(pacientes: list[dict], ahora: datetime) -> list[dict]:
    """pacientes: dicts con 'nivel' (KTAS actual) y 'llegada' (datetime con zona).

    Devuelve copias ordenadas con: espera_min, objetivo_min, restante_min, estado y posicion.
    """
    filas = []
    for p in pacientes:
        espera = (ahora - p["llegada"]).total_seconds() / 60
        objetivo = TIEMPO_OBJETIVO_MIN[p["nivel"]]
        # plazo efectivo: se acorta según la probabilidad de que el paciente sea más grave de lo asignado
        efectivo = plazo_efectivo(p["nivel"], p.get("probabilidades"))
        fila = dict(p)
        fila.update(
            espera_min=espera, objetivo_min=objetivo, restante_min=efectivo - espera, plazo_efectivo_min=efectivo,
            estado=estado_espera(p["nivel"], espera),
            limite=p["llegada"] + timedelta(minutes=objetivo),
        )
        if p.get("ultima_evaluacion") is not None:
            fila["minutos_desde_eval"] = (ahora - p["ultima_evaluacion"]).total_seconds() / 60
        filas.append(fila)
    filas.sort(key=_clave)
    for i, f in enumerate(filas, 1):
        f["posicion"] = i
    return filas


def resumen_cola(cola: list[dict]) -> dict:
    return {
        "total": len(cola),
        "vencidos": sum(1 for p in cola if p["estado"] == "vencido"),
        "por_vencer": sum(1 for p in cola if p["estado"] == "por vencer"),
        "criticos": sum(1 for p in cola if p["nivel"] <= 2),
        "por_nivel": {n: sum(1 for p in cola if p["nivel"] == n) for n in range(1, 6)},
    }
