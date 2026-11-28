"""Lector del motivo escrito: encuentra señales de alarma en el texto libre, con manejo de negaciones.

Las señales se aplican automáticamente (sin pasos extra); el personal puede quitar una si es un falso positivo.
Las señales fijan un PISO de gravedad (el nivel nunca baja de ahí) y proponen una categoría de motivo.

Opcional: un LLM puede proponer señales adicionales con un esquema cerrado (`extraer_con_llm`); solo se
aceptan las que están en el catálogo y cuya cita textual existe en lo escrito. Sin LLM todo funciona igual.
"""
from __future__ import annotations

import json
import re
import unicodedata

# bandera -> (patrón, etiqueta, nivel mínimo, categoría sugerida)
BANDERAS = {
    "dolor_toracico": (r"dolor (de|en el|en) (pecho|torax)|opresion (en el )?(pecho|toracica)|dolor toracico", "Dolor de pecho", 2, "dolor_toracico"),
    "disnea": (r"(dificultad|falta de aire|ahogo)( para respirar)?|no puede respirar|se ahoga|disnea", "Dificultad para respirar", 2, "respiratorio"),
    "sincope": (r"desmayo|se desmayo|perdio (el )?conocimiento|sincope|perdida de (la )?conciencia", "Pérdida de conciencia", 2, "convulsion_sincope_vertigo"),
    "convulsion": (r"convulsion|convulsiono|ataque epileptico|crisis convulsiva", "Convulsión", 2, "convulsion_sincope_vertigo"),
    "deficit_neurologico": (r"(debilidad|paralisis|adormecimiento) (de un lado|en un lado|del brazo|de la cara|facial)|cara caida|dificultad para hablar|habla (enredada|arrastrada)|no puede hablar", "Posible déficit neurológico", 2, "neurologico"),
    "sangrado_importante": (r"(sangrado|hemorragia) (abundante|profuso|masivo|que no para)|vomit\w* sangre|sangre en (las )?heces|heces negras", "Sangrado importante", 2, "sangrado"),
    "alergia_grave": (r"(hinchazon|inflamacion) (de )?(labios|lengua|garganta|cara)|cierre de (la )?garganta|anafilaxia", "Posible reacción alérgica grave", 2, None),
    "ideacion_suicida": (r"quiere (quitarse la vida|morir|suicidarse)|ideas? (de )?suicid\w*|intento (de )?suicid\w*", "Riesgo suicida", 2, "psiquiatrico"),
    "embarazo_sangrado": (r"embarazada.{0,30}(sangrado|dolor fuerte)|(sangrado|dolor fuerte).{0,30}embarazada", "Embarazo con sangrado o dolor", 2, "ginecologico"),
    "trauma_grave": (r"accidente de (transito|moto|auto|carro)|atropell\w*|caida de (altura|techo|escalera)|herida de (bala|arma)|apunalad\w*", "Trauma de alta energía", 2, "trauma_lesion"),
}
NEGADORES = {"no", "sin", "niega", "negó", "nego", "ni", "ausencia", "descarta", "tampoco"}


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _negada(norm: str, inicio: int) -> bool:
    """¿Hay un negador en las 4 palabras anteriores a la coincidencia (sin cruzar una coma o punto)?"""
    previo = re.split(r"[.,;:]", norm[:inicio])[-1].split()[-4:]
    return any(p in NEGADORES for p in previo)


def leer(texto: str) -> list[dict]:
    """Devuelve [{"bandera","etiqueta","cita","nivel_minimo","categoria"}] de las señales NO negadas."""
    if not texto or not texto.strip():
        return []
    norm = _norm(texto)
    out = []
    for clave, (patron, etiqueta, nivel, cat) in BANDERAS.items():
        for m in re.finditer(patron, norm):
            if not _negada(norm, m.start()):
                out.append({"bandera": clave, "etiqueta": etiqueta, "cita": texto[m.start():m.end()] if len(texto) == len(norm) else m.group(0),
                            "nivel_minimo": nivel, "categoria": cat})
                break
    return out


# ------------------------------------------------------------------------------ extractor opcional (LLM)
INSTRUCCION_LLM = (
    "Del texto de un motivo de consulta, extrae SOLO señales de alarma que estén afirmadas (no negadas). "
    "Responde únicamente JSON: {\"senales\": [{\"bandera\": <una de: %s>, \"cita\": <fragmento literal del texto>}]}. "
    "Si no hay ninguna, {\"senales\": []}. No agregues nada más."
)


def extraer_con_llm(texto: str, transporte, api_key: str = "", modelo: str = "claude-sonnet-5-5") -> list[dict]:
    """Esquema cerrado + validación: descarta banderas fuera del catálogo y citas que no aparecen en el texto."""
    cuerpo = {"model": modelo, "max_tokens": 300,
              "messages": [{"role": "user", "content": INSTRUCCION_LLM % ", ".join(BANDERAS) + "\n\nTexto:\n" + texto}]}
    cab = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    try:
        r = transporte("https://api.anthropic.com/v1/messages", cab, cuerpo)
        bruto = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        datos = json.loads(bruto[bruto.index("{"): bruto.rindex("}") + 1])
    except Exception:
        return []
    out, norm = [], _norm(texto)
    for s in datos.get("senales", []):
        b, cita = s.get("bandera"), str(s.get("cita", ""))
        if b in BANDERAS and cita and _norm(cita) in norm and not _negada(norm, norm.index(_norm(cita))):
            _, etiqueta, nivel, cat = BANDERAS[b]
            out.append({"bandera": b, "etiqueta": etiqueta, "cita": cita, "nivel_minimo": nivel, "categoria": cat})
    return out


def combinar(a: list[dict], b: list[dict]) -> list[dict]:
    vistos, out = set(), []
    for s in a + b:
        if s["bandera"] not in vistos:
            vistos.add(s["bandera"]); out.append(s)
    return out
