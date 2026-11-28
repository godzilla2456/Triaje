"""Casos de ejemplo para probar el formulario y para poblar la cola en una demostración."""
from __future__ import annotations

from datetime import datetime, timedelta

from . import db
from .modelo import ModeloTriaje

def _p(sex, age, inj, motivo, mental, pain, nrs, sbp, dbp, hr, rr, bt, sat):
    return {"Sex": sex, "Age": age, "Injury": inj, "Chief_complain": motivo,
            "Mental": mental, "Pain": pain, "NRS_pain": nrs, "SBP": sbp, "DBP": dbp, "HR": hr,
            "RR": rr, "BT": bt, "Saturation": sat}

EJEMPLOS = {
    "Estable: dolor de espalda": _p(2, 34, 1, "dolor_musculoesqueletico", 1, 1, 4, 122, 78, 76, 16, 36.6, 99),
    "Dificultad respiratoria (sat 80 %)": _p(2, 62, 1, "respiratorio", 1, 0, 0, 135, 85, 110, 28, 37.2, 80),
    "Dolor torácico en adulto mayor": _p(2, 71, 1, "dolor_toracico", 1, 1, 7, 160, 95, 105, 22, 36.8, 94),
    "Fiebre alta con hipotensión": _p(1, 58, 1, "infeccioso_sistemico", 2, 0, 0, 82, 50, 124, 26, 39.4, 93),
    "Sin respuesta": _p(2, 77, 1, "neurologico", 4, 0, 0, 100, 60, 58, 10, 36.0, 91),
    "Cefalea leve": _p(1, 28, 1, "cefalea", 1, 1, 5, 118, 76, 82, 16, 36.5, 98),
}

# (nombre, ejemplo, minutos de espera simulados, signos no medidos opcionales)
COLA_DEMO = [
    ("Paciente 001", "Estable: dolor de espalda", 95),
    ("Paciente 002", "Cefalea leve", 40),
    ("Paciente 003", "Dolor torácico en adulto mayor", 12),
    ("Paciente 004", "Fiebre alta con hipotensión", 6),
    ("Paciente 005", "Dificultad respiratoria (sat 80 %)", 3),
    ("Paciente 006", "Sin respuesta", 1),
    ("Paciente 007", "Dolor torácico en adulto mayor", 20, ("SBP", "DBP", "Saturation")),   # llegó sin signos completos
]


def sembrar_si_vacia(modelo: ModeloTriaje, ruta=None) -> int:
    """Carga la cola de demostración solo si la base de datos está totalmente vacía (ningún paciente, ni atendido).
    Se puede desactivar con la variable de entorno TRIAJE_DEMO_AUTO=0. Devuelve cuántos pacientes cargó."""
    import os
    if os.environ.get("TRIAJE_DEMO_AUTO", "1") == "0":
        return 0
    if db.pacientes_en_espera(ruta=ruta) or db.contar_atendidos(ruta=ruta):
        return 0
    return cargar_cola_demo(modelo, ruta=ruta)


def cargar_cola_demo(modelo: ModeloTriaje, ahora: datetime | None = None, ruta=None) -> int:
    ahora = ahora or db.ahora_utc()
    import numpy as np
    for nombre, clave, minutos, *sin in COLA_DEMO:
        datos = dict(EJEMPLOS[clave])
        for c in (sin[0] if sin else ()):
            datos[c] = np.nan
        r = modelo.evaluar(datos)
        db.registrar_paciente(None, datos, r, llegada=ahora - timedelta(minutes=minutos), ruta=ruta)   # código automático
    return len(COLA_DEMO)
