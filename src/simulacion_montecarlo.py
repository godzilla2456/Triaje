"""Simulación Monte Carlo de la cola de urgencias, por ticks de 1 minuto, para comparar políticas de priorización.

Método Monte Carlo: el resultado de un solo día simulado depende del azar (cuándo llegan los pacientes, de qué nivel son, qué pacientes
el triaje subestima o sobreestima). Por eso cada política se simula en `semillas` réplicas independientes (semillas distintas del
generador aleatorio) y se informa el **promedio** y su **intervalo de confianza del 95 %** (± 1.96 · error estándar entre réplicas).
Las cuatro políticas se comparan con las mismas semillas (números aleatorios comunes), de modo que la diferencia entre políticas no
se debe a que una tuvo «más suerte» que otra.

ES UNA SIMULACIÓN CON SUPUESTOS EXPLÍCITOS (no datos reales): llegadas Poisson, tiempos de atención fijos por
nivel, errores de triaje con las tasas medidas en la prueba y un riesgo estimado por el sistema que se
parece al real (más alto en los pacientes subtriados). Sirve para ver diferencias entre políticas y su
sensibilidad, no para afirmar resultados clínicos.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OBJETIVO = {1: 0, 2: 15, 3: 30, 4: 60, 5: 120}
ATENCION_MIN = {1: 30, 2: 20, 3: 15, 4: 10, 5: 8}
MEZCLA = {1: 0.02, 2: 0.13, 3: 0.40, 4: 0.35, 5: 0.10}      # supuesto
POLITICAS = ("llegada", "nivel_estricto", "plazo", "plazo_vigia")


def _clave(pol, p, t):
    espera = t - p["llegada"]
    if pol == "llegada":
        return (p["llegada"],)
    if pol == "nivel_estricto":
        return (p["asig"], p["llegada"])
    obj = OBJETIVO[p["asig"]]
    if pol == "plazo_vigia":
        obj = obj * (1 - min(0.5, p["p_sub"]))
    grupo = 0 if p["asig"] == 1 else 1 if p["asig"] == 2 else 2
    return (grupo, obj - espera, p["llegada"])


def simular(politica: str, llegadas_h: float = 12, medicos: int = 3, horas: int = 24, subtriaje: float = 0.012,
            sobretriaje: float = 0.03, semilla: int = 0) -> dict:
    rng = np.random.default_rng(semilla)
    niveles, probs = list(MEZCLA), list(MEZCLA.values())
    cola, libres_en, hechos = [], [0] * medicos, []
    for t in range(horas * 60):
        for _ in range(rng.poisson(llegadas_h / 60)):
            real = int(rng.choice(niveles, p=probs))
            asig = real
            u = rng.random()
            if u < subtriaje and real < 5:
                asig = real + 1
            elif u > 1 - sobretriaje and real > 1:
                asig = real - 1
            p_sub = float(np.clip(rng.beta(6, 4) if asig > real else rng.beta(1, 14), 0, 1))
            cola.append({"real": real, "asig": asig, "llegada": t, "p_sub": p_sub})
        for m in range(medicos):
            if libres_en[m] <= t and cola:
                cola.sort(key=lambda p: _clave(politica, p, t))
                p = cola.pop(0)
                libres_en[m] = t + ATENCION_MIN[p["real"]]
                hechos.append({**p, "espera": t - p["llegada"]})
    for p in cola:
        hechos.append({**p, "espera": horas * 60 - p["llegada"], "sin_atender": True})
    esp = np.array([h["espera"] for h in hechos], float)
    real = np.array([h["real"] for h in hechos])
    asig = np.array([h["asig"] for h in hechos])
    fuera = np.array([h["espera"] > OBJETIVO[h["real"]] for h in hechos])
    sub = asig > real
    graves = real <= 2
    f = lambda m: float(m) if np.isfinite(m) else None
    return {"pacientes": len(hechos),
            "espera_media_min": f(esp.mean()),
            "espera_media_graves_min": f(esp[graves].mean()) if graves.any() else None,
            "espera_media_subtriados_min": f(esp[sub].mean()) if sub.any() else None,
            "pct_fuera_de_plazo_real": f(fuera.mean() * 100),
            "pct_graves_fuera_de_plazo": f(fuera[graves].mean() * 100) if graves.any() else None,
            "n_subtriados": int(sub.sum())}


METRICAS_CON_IC = ("espera_media_graves_min", "espera_media_subtriados_min", "pct_graves_fuera_de_plazo")


def comparar(semillas: int = 100, **kw) -> dict:
    """Monte Carlo: `semillas` réplicas por política; devuelve el promedio de cada métrica y, para las principales, el semiancho
    del intervalo de confianza del 95 % del promedio (`<métrica>_ic95`)."""
    out = {}
    for pol in POLITICAS:
        runs = [simular(pol, semilla=s, **kw) for s in range(semillas)]
        out[pol] = {k: (float(np.nanmean([r[k] for r in runs if r[k] is not None])) if any(r[k] is not None for r in runs) else None)
                    for k in runs[0]}
        out[pol]["replicas"] = semillas
        for k in METRICAS_CON_IC:
            v = np.array([r[k] for r in runs if r[k] is not None], dtype=float)
            out[pol][k + "_ic95"] = float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    return out


def sensibilidad(semillas: int = 100) -> dict:
    res = {"base": comparar(semillas)}
    res["mas_carga"] = comparar(semillas, llegadas_h=16)
    res["menos_medicos"] = comparar(semillas, medicos=2)
    res["mas_subtriaje"] = comparar(semillas, subtriaje=0.05)
    return res


if __name__ == "__main__":
    r = sensibilidad()
    Path(__file__).resolve().parents[1].joinpath("docs", "simulacion_montecarlo.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    for esc, d in r.items():
        print("==", esc)
        for pol, m in d.items():
            print(f"{pol:15s}", {k: round(v, 1) for k, v in m.items() if v is not None and k != 'pacientes'})
