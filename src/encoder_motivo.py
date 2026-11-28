"""Sugerencia de categoría del motivo a partir del texto libre en español (encoder + abstención).

Qué hace: compara el texto con frases de referencia por categoría usando un codificador de oraciones multilingüe
(`paraphrase-multilingual-MiniLM-L12-v2`). Solo propone una categoría si gana a la segunda por un margen claro
(MARGEN_MINIMO). Si no está seguro, no propone nada.

Cómo se usa (autonomía asimétrica): el agente evalúa también con la categoría sugerida y se queda con el nivel MÁS
GRAVE; nunca baja el nivel (ver agente.py). Es opcional: sin `sentence-transformers` instalado el sistema funciona igual.

Evidencia (notebooks/Sistema_Triaje_v2.ipynb, sección 11, experimento 1c): con referencia en español y margen 0.10 responde en ≈ 43 % de las
frases, acierta ≈ 0.96 cuando responde y no cometió errores graves en 54 + 34 frases de prueba (escritas por el equipo,
por lo que con texto real se espera peor). Es una ayuda, no una decisión.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .explicabilidad import ETIQUETA_MOTIVO

NOMBRE_ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
MARGEN_MINIMO = 0.10
VERSION_REFERENCIA = "1.0 (2026-11-26)"

REFERENCIA = {
 "dolor_toracico": ["dolor torácico", "me duele el lado izquierdo del pecho", "presión en el pecho que se va al brazo", "punzada en el pecho", "dolor en el esternón", "dolor precordial"],
 "respiratorio": ["dificultad respiratoria", "no puedo respirar bien", "sensación de asfixia", "tos persistente con flema", "silbidos al respirar", "disnea"],
 "convulsion_sincope_vertigo": ["pérdida de conciencia", "ataque convulsivo", "se desvaneció", "episodio de síncope", "sensación de que todo da vueltas", "mareos"],
 "cefalea": ["dolor de cabeza", "jaqueca", "cefalea pulsátil", "dolor de cabeza con náuseas", "migraña"],
 "dolor_abdominal": ["dolor de estómago", "dolor en el abdomen", "cólico abdominal", "dolor en la boca del estómago", "dolor en la parte baja del vientre"],
 "digestivo": ["diarrea", "vómitos", "estreñimiento", "acidez y reflujo", "deposiciones líquidas"],
 "trauma_lesion": ["accidente de tránsito", "golpe en la cabeza", "corte profundo", "esguince", "quemadura", "caída de una escalera"],
 "dolor_musculoesqueletico": ["dolor lumbar", "dolor de cuello", "dolor en el hombro", "dolor en la cadera", "dolor de articulaciones", "contractura muscular"],
 "neurologico": ["parálisis facial", "hormigueo y adormecimiento en un brazo", "pérdida de fuerza en las piernas", "problemas para caminar", "confusión", "dificultad para entender"],
 "infeccioso_sistemico": ["fiebre", "temperatura alta", "malestar general con fiebre", "escalofríos y sudoración", "infección generalizada"],
 "ocular": ["ojo rojo", "dolor ocular", "pérdida de visión", "cuerpo extraño en el ojo", "ojo inflamado"],
 "urinario": ["ardor al orinar", "orina con sangre", "dolor de riñón", "no puede orinar", "infección urinaria"],
 "sangrado": ["hemorragia", "epistaxis", "sangrado que no para", "sangrado después de una herida"],
 "ginecologico": ["dolor pélvico", "hemorragia vaginal", "embarazada con dolor", "retraso menstrual con dolor", "flujo vaginal", "dolor menstrual intenso"],
 "psiquiatrico": ["crisis de ansiedad", "ideas de hacerse daño", "agitación", "intento de suicidio", "depresión", "alucinaciones"],
 "dermatologico": ["sarpullido", "ronchas", "picazón en la piel", "lesión en la piel", "alergia en la piel"],
 "otorrinolaringologico": ["dolor de oreja", "zumbido en el oído", "congestión nasal", "amígdalas inflamadas", "pérdida de la audición"],
 "cardiaco": ["taquicardia", "latidos irregulares", "corazón acelerado", "presión alta", "presión baja", "paro cardíaco previo"],
}


def codificador_transformer() -> Callable[[list[str]], np.ndarray] | None:
    """Devuelve una función frases -> matriz normalizada, o None si `sentence-transformers` no está instalado."""
    try:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(NOMBRE_ENCODER)
    except Exception:
        return None
    return lambda frases: np.asarray(enc.encode(list(frases), normalize_embeddings=True))


class SugeridorMotivo:
    """`codificador(frases) -> matriz` (filas normalizadas). Si no se da, se intenta cargar el Transformer."""

    def __init__(self, codificador: Callable[[list[str]], np.ndarray] | None = None, margen: float = MARGEN_MINIMO,
                 referencia: dict[str, list[str]] | None = None):
        self.codificador = codificador if codificador is not None else codificador_transformer()
        self.margen = margen
        self.referencia = referencia or REFERENCIA
        self._cats: list[str] = []
        self._proto: np.ndarray | None = None
        if self.codificador is not None:
            self._cats = list(self.referencia)
            p = np.vstack([self._norm(self.codificador(self.referencia[c])).mean(0) for c in self._cats])
            self._proto = self._norm(p)

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        m = np.atleast_2d(np.asarray(m, dtype=float))
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)

    @property
    def disponible(self) -> bool:
        return self._proto is not None

    def sugerir(self, texto: str | None) -> dict | None:
        """{"categoria","etiqueta","margen"} o None si no hay texto, no está disponible o no está seguro."""
        if not self.disponible or not texto or not texto.strip():
            return None
        try:
            x = self._norm(self.codificador([texto.strip()]))
            sim = (x @ self._proto.T)[0]
        except Exception:
            return None
        orden = np.argsort(-sim)
        margen = float(sim[orden[0]] - sim[orden[1]])
        if margen < self.margen:
            return None
        c = self._cats[orden[0]]
        return {"categoria": c, "etiqueta": ETIQUETA_MOTIVO.get(c, c), "margen": round(margen, 3)}
