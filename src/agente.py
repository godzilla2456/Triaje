"""Agente de triaje: orquesta el análisis y deja un registro de cada paso.

Qué hace con la información (todo en milisegundos, sin red):
  1. Lee el texto escrito y busca señales de alarma (con negaciones); se aplican solas y el personal puede quitar una si es un falso positivo.
  2. Verifica la consistencia de los datos y señala lo que conviene confirmar.
  3. Estima P(nivel KTAS) aunque falten signos vitales, decide por costo esperado y entrega un rango de niveles plausibles.
  4. Si faltan datos, sugiere cuál medir primero (el que más reduce el riesgo).
  5. Redacta un resumen (plantilla; un LLM opcional solo mejora la redacción y no puede cambiar el nivel).

Límites: el nivel lo calculan el modelo y las reglas; la IA no tiene autoridad clínica. Una señal del texto solo
sube el piso de gravedad si el personal la confirma. Los LLM nunca reciben nombre ni documento del paciente.
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from . import consistencia, lector_texto
from .cola import NOMBRE_NIVEL, TIEMPO_OBJETIVO_MIN
from .explicabilidad import ETIQUETA_MOTIVO, MENTAL, SEXO
from .modelo import VOI_MINIMO
from .preprocesamiento import NOMBRES_VARIABLES, SIGNOS_VITALES, validar_signos


@dataclass
class Paso:
    herramienta: str
    detalle: str
    ms: float = 0.0


@dataclass
class InformeAgente:
    resultado: object                                  # modelo.Resultado
    motivo: str
    banderas: list[dict] = field(default_factory=list)       # señales de alarma detectadas en el texto
    banderas_aplicadas: list[str] = field(default_factory=list)
    motivo_sugerido: dict | None = None                # {"categoria","etiqueta","margen"} según el texto (encoder), si hubo
    motivo_sugerido_subio: bool = False                # True si evaluar con esa categoría dio un nivel más grave y se usó
    contradicciones: list[dict] = field(default_factory=list)
    medir_primero: dict | None = None                  # {"variable","etiqueta","ganancia"}
    avisos: list[str] = field(default_factory=list)
    explicacion: dict | None = None
    accion: str = ""
    resumen: str = ""
    resumen_por_llm: bool = False
    pasos: list[Paso] = field(default_factory=list)


def _signos_txt(d: dict) -> str:
    def f(k, fmt, u):
        v = d.get(k)
        return None if v is None or pd.isna(v) else fmt.format(v) + u
    pa = f"PA {d['SBP']:.0f}/{d['DBP']:.0f} mmHg" if all(d.get(k) is not None and not pd.isna(d.get(k)) for k in ("SBP", "DBP")) else None
    partes = [pa, f("HR", "FC {:.0f}", " lpm"), f("RR", "FR {:.0f}", " rpm"), f("BT", "T {:.1f}", " °C"), f("Saturation", "SpO2 {:.0f}", " %")]
    partes = [x for x in partes if x]
    return "Signos: " + ", ".join(partes) + "." if partes else "Sin signos vitales medidos."


def resumen_plantilla(datos: dict, res, motivo: str, exp: dict | None, accion: str,
                      banderas: list[str] | None = None) -> str:
    """Resumen clínico controlado (sin IA generativa). Siempre disponible."""
    sexo = SEXO.get(int(datos["Sex"]), "Paciente").lower()
    nivel = res.nivel_sistema
    partes = [
        f"Paciente {sexo} de {int(datos['Age'])} años. "
        f"Motivo de consulta: {ETIQUETA_MOTIVO.get(motivo, motivo)}. Estado mental: {MENTAL.get(int(datos['Mental']), '?').lower()}.",
        _signos_txt(datos) + (f" Dolor {int(datos['NRS_pain'])}/10." if int(datos["Pain"]) == 1 and not pd.isna(datos["NRS_pain"]) else
                              " Sin dolor." if int(datos["Pain"]) == 0 else ""),
        f"Nivel sugerido: KTAS {nivel} ({NOMBRE_NIVEL[nivel]})"
        + (f"; los datos son compatibles con KTAS {min(res.conjunto)}–{max(res.conjunto)}" if len(res.conjunto) > 1 else "")
        + (f"; las reglas clínicas exigen KTAS {res.nivel_reglas} por: {', '.join(res.motivos_reglas)}." if res.motivos_reglas
           else "; ninguna regla clínica se activó."),
    ]
    if banderas:
        partes.append("Señales de alarma en el texto: " + ", ".join(banderas) + ".")
    if res.faltantes:
        partes.append("No medido: " + ", ".join(NOMBRES_VARIABLES[c].lower() for c in res.faltantes) + ".")
    if exp and exp.get("sube"):
        partes.append("Factores que aumentan la prioridad: " + ", ".join(
            f"{f['etiqueta'].lower()} ({f['valor']})" for f in exp["sube"][:3]) + ".")
    partes.append(accion)
    return " ".join(partes)


def accion_recomendada(res) -> str:
    n = res.nivel_sistema
    objetivo = TIEMPO_OBJETIVO_MIN[n]
    return ("Atención inmediata." if n == 1 else f"Atender en un máximo de {objetivo} min.")


# ------------------------------------------------------------------------------ IA generativa (opcional)
class RedactorLLM:
    """Mejora la redacción del resumen con un LLM (API de mensajes de Anthropic). Opcional.

    `transporte(url, cabeceras, cuerpo_dict) -> dict` es inyectable para las pruebas; por defecto usa urllib.
    """

    URL = "https://api.anthropic.com/v1/messages"
    INSTRUCCION = (
        "Eres un asistente de un servicio de emergencias. Reescribe el siguiente resumen de triaje en español, "
        "claro y en un solo párrafo de máximo 90 palabras, para personal de enfermería. Reglas estrictas: "
        "no agregues datos, diagnósticos ni recomendaciones que no estén en el texto; conserva todos los "
        "números y el nivel KTAS exactamente; no cambies el nivel. Devuelve solo el párrafo."
    )

    def __init__(self, api_key: str, modelo: str = "claude-sonnet-5-5", transporte: Callable | None = None,
                 tiempo_max: float = 15.0):
        self.api_key, self.modelo, self.tiempo_max = api_key, modelo, tiempo_max
        self.transporte = transporte or self._http

    def _http(self, url, cabeceras, cuerpo):
        req = urllib.request.Request(url, data=json.dumps(cuerpo).encode(), headers=cabeceras, method="POST")
        with urllib.request.urlopen(req, timeout=self.tiempo_max) as r:
            return json.loads(r.read())

    def redactar(self, resumen_base: str, nivel: int) -> str | None:
        """Devuelve el texto del LLM o None si falló o no pasó la validación."""
        cuerpo = {"model": self.modelo, "max_tokens": 400,
                  "messages": [{"role": "user", "content": f"{self.INSTRUCCION}\n\nResumen:\n{resumen_base}"}]}
        cab = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        try:
            r = self.transporte(self.URL, cab, cuerpo)
            texto = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text").strip()
        except Exception:
            return None
        return texto if valida_redaccion(texto, nivel) else None


def valida_redaccion(texto: str, nivel: int) -> bool:
    """El texto del LLM solo se acepta si no está vacío y menciona únicamente el nivel KTAS calculado."""
    import re
    if not texto or len(texto) > 1200:
        return False
    niveles = set(re.findall(r"KTAS\s*(\d)", texto, flags=re.IGNORECASE))
    return niveles == {str(nivel)}


# ------------------------------------------------------------------------------ agente
class AgenteTriaje:
    def __init__(self, modelo, explicador=None, redactor: RedactorLLM | None = None, extractor: Callable | None = None,
                 sugeridor=None):
        """`extractor(texto) -> list[dict]` es opcional (p. ej. un LLM con esquema cerrado).
        `sugeridor` (encoder_motivo.SugeridorMotivo) es opcional: sugiere la categoría del motivo desde el texto."""
        self.modelo, self.explicador, self.redactor, self.extractor = modelo, explicador, redactor, extractor
        self.sugeridor = sugeridor

    def sugerir_motivo(self, texto: str | None) -> dict | None:
        if self.sugeridor is None:
            return None
        try:
            return self.sugeridor.sugerir(texto)
        except Exception:
            return None

    def leer_texto(self, texto: str | None) -> list[dict]:
        base = lector_texto.leer(texto or "")
        if self.extractor is not None and texto and texto.strip():
            try:
                base = lector_texto.combinar(base, self.extractor(texto))
            except Exception:
                pass
        return base

    def procesar(self, datos: dict, texto_motivo: str | None = None, descartadas: list[str] | None = None) -> InformeAgente:
        """datos: las 13 variables (los signos vitales pueden venir vacíos). Las señales de alarma del texto se aplican
        automáticamente (fijan un piso de gravedad); `descartadas` son las que el personal quitó por ser falsos positivos."""
        datos = dict(datos)
        pasos: list[Paso] = []

        def paso(nombre, detalle, t0):
            pasos.append(Paso(nombre, detalle, (time.perf_counter() - t0) * 1000))

        # 1) leer el texto
        t0 = time.perf_counter()
        banderas = self.leer_texto(texto_motivo)
        paso("leer_texto", f"{len(banderas)} señales de alarma encontradas" if banderas else "sin señales de alarma", t0)
        sugerido = self.sugerir_motivo(texto_motivo)
        quitadas = set(descartadas or [])
        aplicadas = [b["bandera"] for b in banderas if b["bandera"] not in quitadas]
        piso = min([b["nivel_minimo"] for b in banderas if b["bandera"] in aplicadas], default=5)

        # 2) validar y verificar consistencia
        t0 = time.perf_counter()
        problemas = validar_signos(datos)
        errores = [m for tipo, m in problemas if tipo == "error"]
        avisos = [m for tipo, m in problemas if tipo == "aviso"]
        if errores:
            raise ValueError("; ".join(errores))
        contradicciones = consistencia.verificar(datos)
        paso("verificar_consistencia", f"{len(contradicciones)} cosas por confirmar", t0)

        # 3) estimar
        t0 = time.perf_counter()
        res = self.modelo.evaluar(datos)
        subio = False
        if sugerido and "motivo_texto" not in quitadas and sugerido["categoria"] != datos["Chief_complain"]:
            # autonomía asimétrica: se evalúa también con la categoría que sugiere el texto y se usa el nivel MÁS GRAVE
            alt = self.modelo.evaluar({**datos, "Chief_complain": sugerido["categoria"]})
            if alt.nivel_sistema < res.nivel_sistema:
                alt.motivos_reglas = alt.motivos_reglas + [f"motivo sugerido por el texto: {sugerido['etiqueta'].lower()}"]
                res, subio = alt, True
        if piso < res.nivel_sistema:                      # la señal del texto fija un piso de gravedad
            res.nivel_sistema = piso
            res.motivos_reglas = res.motivos_reglas + [b["etiqueta"].lower() + " (texto)" for b in banderas if b["bandera"] in aplicadas]
            res.nivel_reglas = min(res.nivel_reglas, piso)
            res.conjunto = sorted(set(res.conjunto) | {piso})
            p = list(res.probabilidades)
            exceso = sum(p[piso:]); res.probabilidades = [*p[:piso - 1], p[piso - 1] + exceso, *([0.0] * (5 - piso))]
        if sugerido:
            paso("sugerir_motivo", f"{sugerido['etiqueta']} (margen {sugerido['margen']})" + (" · subió el nivel" if subio else " · no cambia el nivel"), time.perf_counter())
        paso("estimar", f"KTAS {res.nivel_sistema}, plausibles {min(res.conjunto)}–{max(res.conjunto)}, "
                        f"reglas KTAS {res.nivel_reglas}, faltan {len(res.faltantes)} signos", t0)

        # 4) qué medir primero
        medir = None
        if res.voi and res.voi[0]["ganancia"] >= VOI_MINIMO:
            v = res.voi[0]
            medir = {"variable": v["variable"], "etiqueta": NOMBRES_VARIABLES.get(v["variable"], v["variable"]), "ganancia": v["ganancia"]}
        if res.atipico is not None:
            paso("detectar_atipicos", ("atípico: " + (", ".join(res.atipico["variables"]) or "combinación rara de datos") + " · no cambia el nivel")
                 if res.atipico["atipico"] else "dentro de lo habitual", time.perf_counter())
        paso("valor_informacion", medir["etiqueta"] if medir else "nada que medir cambiaría la decisión", time.perf_counter())

        # 5) explicar (SHAP, técnico)
        exp = None
        if self.explicador is not None and not res.faltantes:
            t0 = time.perf_counter()
            try:
                x = self.modelo._a_matriz(pd.DataFrame([datos])[self.modelo.columnas])
                exp = self.explicador.explicar(x, datos, ETIQUETA_MOTIVO.get(datos["Chief_complain"], datos["Chief_complain"]))
                paso("explicar", f"{len(exp['sube'])} factores aumentan la prioridad", t0)
            except Exception as e:
                paso("explicar", f"no disponible ({type(e).__name__})", t0)

        # 6) resumen
        t0 = time.perf_counter()
        accion = accion_recomendada(res)
        etq = [b["etiqueta"] for b in banderas if b["bandera"] in aplicadas]
        base = resumen_plantilla(datos, res, datos["Chief_complain"], exp, accion, etq)
        resumen, por_llm = base, False
        if self.redactor is not None:
            texto = self.redactor.redactar(base, res.nivel_sistema)
            if texto:
                resumen, por_llm = texto, True
        paso("redactar_resumen", "LLM" if por_llm else "plantilla", t0)

        return InformeAgente(resultado=res, motivo=datos["Chief_complain"], banderas=banderas, banderas_aplicadas=aplicadas,
                             motivo_sugerido=sugerido, motivo_sugerido_subio=subio,
                             contradicciones=contradicciones, medir_primero=medir, avisos=avisos, explicacion=exp,
                             accion=accion, resumen=resumen, resumen_por_llm=por_llm, pasos=pasos)
