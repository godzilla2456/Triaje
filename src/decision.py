"""Decisión bajo incertidumbre: costos asimétricos y conjunto de niveles plausibles (predicción conforme).

* El nivel NO se elige como «el más probable» sino como el que MINIMIZA EL COSTO ESPERADO: asignar un nivel
  menos grave que el real (subtriaje) cuesta mucho más que asignar uno más grave (sobretriaje), y más cuanto
  más grave es el paciente. Así «el más grave si dudan» deja de ser una regla arbitraria: es la consecuencia
  de la matriz de costos.
* Además se entrega un conjunto de niveles plausibles con cobertura garantizada (≈ 95 %) bajo el supuesto de
  intercambiabilidad: es la forma operativa de «reconocer sus límites».
"""
from __future__ import annotations

import numpy as np

NIVELES = (1, 2, 3, 4, 5)

# Costo de asignar un nivel MENOS grave que el real, por nivel de diferencia, según el nivel real.
# (Valores por defecto; `src/calibrar.py` los puede reemplazar y deja el análisis de sensibilidad en models/.)
PESO_SUBTRIAJE = {1: 20.0, 2: 10.0, 3: 4.0, 4: 2.0, 5: 1.0}
PESO_SOBRETRIAJE = 1.0     # costo por nivel de asignar uno MÁS grave que el real


def matriz_costos(peso_subtriaje: dict | None = None, peso_sobretriaje: float = PESO_SOBRETRIAJE) -> np.ndarray:
    """C[real-1, asignado-1]."""
    w = {int(k): float(v) for k, v in (peso_subtriaje or PESO_SUBTRIAJE).items()}
    c = np.zeros((5, 5))
    for t in NIVELES:
        for a in NIVELES:
            if a > t:                    # subtriaje: se asigna menos grave de lo que era
                c[t - 1, a - 1] = w[t] * (a - t)
            elif a < t:                  # sobretriaje
                c[t - 1, a - 1] = peso_sobretriaje * (t - a)
    return c


def costo_esperado(p: np.ndarray, c: np.ndarray) -> np.ndarray:
    """p: (..., 5) distribución sobre el nivel real -> costo esperado de asignar cada nivel (..., 5)."""
    return np.asarray(p) @ c


def decidir(p: np.ndarray, c: np.ndarray) -> np.ndarray | int:
    """Nivel (1-5) de menor costo esperado. En empate gana el más grave (menor número)."""
    costos = costo_esperado(p, c)
    nivel = costos.argmin(-1) + 1          # argmin devuelve el primero: el más grave
    return int(nivel) if np.ndim(nivel) == 0 else nivel


def conjunto_plausible(p: np.ndarray, q: float | None, nivel: int | None = None) -> list[int]:
    """Niveles con probabilidad >= 1 - q (q: cuantil conforme). Siempre incluye el nivel decidido."""
    umbral = 0.05 if q is None else 1.0 - float(q)
    p = np.asarray(p)
    conjunto = {i + 1 for i in range(5) if p[i] >= umbral}
    conjunto.add(int(p.argmax()) + 1)
    if nivel is not None:
        conjunto.add(int(nivel))
    return sorted(conjunto)


def rango_texto(conjunto: list[int]) -> str:
    """«KTAS 2» o «KTAS 1–3»."""
    lo, hi = min(conjunto), max(conjunto)
    return f"KTAS {lo}" if lo == hi else f"KTAS {lo}–{hi}"


def grupo_faltantes(n_faltantes: int) -> str:
    """Los cuantiles conformes se calibran por grupo (Mondrian): con más datos faltantes el conjunto es más amplio."""
    return "0" if n_faltantes == 0 else "1-2" if n_faltantes <= 2 else "3+"
