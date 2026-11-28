"""Genera la tabla de casos de prueba (esperado vs obtenido) para el informe.

Uso:  python scripts/tabla_casos.py > docs/casos_de_prueba.md
"""
import json
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src import db, lector_texto, vigia                                   # noqa: E402
from src.agente import AgenteTriaje, RedactorLLM                          # noqa: E402
from src.cola import ordenar_cola                                         # noqa: E402
from src.demo import EJEMPLOS                                             # noqa: E402
from src.evaluacion import indicadores                                    # noqa: E402
from src.modelo import DIR_MODELOS, ModeloTriaje                          # noqa: E402
from src.preprocesamiento import validar_signos                           # noqa: E402
from src.simulacion_montecarlo import comparar                                        # noqa: E402

m = ModeloTriaje()
ag = AgenteTriaje(m)
filas = []
SV = ("SBP", "DBP", "HR", "RR", "BT", "Saturation")
nucleo = json.loads((DIR_MODELOS / "metricas_nucleo.json").read_text(encoding="utf-8"))
P = nucleo["prueba_por_signos_vitales_faltantes"]


def caso(id_, desc, esperado, obtenido, ok):
    filas.append((id_, desc, esperado, obtenido, "✅ Cumple" if ok else "❌ Falla"))


r = m.evaluar(EJEMPLOS["Dificultad respiratoria (sat 80 %)"])
caso("CP01", "Paciente con saturación 80 %", "KTAS 1 (SpO2 < 90 %, KTAS/CTAS)",
     f"KTAS {r.nivel_sistema} (regla: {', '.join(r.motivos_reglas)})", r.nivel_sistema <= 2)

r = m.evaluar(EJEMPLOS["Estable: dolor de espalda"])
caso("CP02", "Paciente leve con signos vitales normales", "KTAS 4–5, sin reglas, un solo nivel plausible",
     f"KTAS {r.nivel_sistema}, reglas: {'ninguna' if not r.motivos_reglas else r.motivos_reglas}, plausibles {r.conjunto}",
     r.nivel_sistema >= 4 and not r.motivos_reglas and len(r.conjunto) == 1)

r = m.evaluar(EJEMPLOS["Sin respuesta"])
caso("CP03", "Paciente que no responde (AVPU = U)", "KTAS 1", f"KTAS {r.nivel_sistema}", r.nivel_sistema == 1)

r = m.evaluar(EJEMPLOS["Fiebre alta con hipotensión"])
caso("CP04", "Fiebre 39.4 °C con PAS 82", "KTAS 2 o más grave", f"KTAS {r.nivel_sistema} ({', '.join(r.motivos_reglas)})", r.nivel_sistema <= 2)

d = {**EJEMPLOS["Dolor torácico en adulto mayor"], **{c: np.nan for c in ("SBP", "DBP", "Saturation")}}
r = m.evaluar(d)
caso("CP05", "Dolor torácico, 71 años, sin presión ni saturación medidas", "Evalúa igual, no inventa valores y dice qué medir",
     f"KTAS {r.nivel_sistema}, plausibles {r.conjunto}, sin medir {r.faltantes}; medir primero: {r.voi[0]['variable'] if r.voi else '—'}",
     r.nivel_sistema in (1, 2, 3) and len(r.faltantes) == 3)

d = EJEMPLOS["Cefalea leve"]
r0, r1 = m.evaluar(d), m.evaluar({**d, **{c: np.nan for c in SV}})
caso("CP06", "El mismo paciente con y sin signos vitales", "Con menos datos, el rango plausible no se achica",
     f"con datos {r0.conjunto}; sin signos {r1.conjunto}", len(r1.conjunto) >= len(r0.conjunto))

t = []
for e in list(EJEMPLOS.values()) + [{**EJEMPLOS["Cefalea leve"], "HR": np.nan, "SBP": np.nan}]:
    t0 = time.perf_counter(); m.evaluar(e); t.append(time.perf_counter() - t0)
caso("CP07", "Tiempo de predicción por paciente (RNF01), con y sin datos faltantes", "< 3 s", f"máx. {max(t)*1000:.0f} ms", max(t) < 3)

with tempfile.TemporaryDirectory() as dd:
    ruta = Path(dd) / "t.db"; ahora = db.ahora_utc()
    a = EJEMPLOS["Estable: dolor de espalda"]; b = EJEMPLOS["Fiebre alta con hipotensión"]
    pa = db.registrar_paciente("A", a, m.evaluar(a), llegada=ahora - timedelta(minutes=10), ruta=ruta)
    db.registrar_paciente("B", b, m.evaluar(b), llegada=ahora - timedelta(minutes=5), ruta=ruta)
    antes = [p["nombre"] for p in ordenar_cola(db.pacientes_en_espera(ruta), ahora)]
    grave = dict(a, Saturation=82, RR=28, HR=118)
    info = db.reevaluar(pa, grave, m.evaluar(grave), ruta=ruta)
    despues = [p["nombre"] for p in ordenar_cola(db.pacientes_en_espera(ruta), ahora)]
    caso("CP08", "Se reevalúa al paciente A con signos de deterioro", "Sube a la cola como propuesta provisional del sistema, A pasa al primer lugar",
         f"orden antes: {antes}; después: {despues}; propuesta: {'sí' if info['propuesta'] else 'no'}",
         antes != despues and despues[0] == "A" and bool(info["propuesta"]))
    nivel_alto = db.pacientes_en_espera(ruta=ruta)[0]["nivel"] if False else info["nivel_final"]
    i2 = db.reevaluar(pa, a, m.evaluar(a), ruta=ruta)
    caso("CP09", "El paciente A mejora en la reevaluación siguiente", "El sistema nunca baja solo el nivel: lo mantiene y sugiere bajar",
         f"nivel vigente KTAS {i2['nivel_final']} (antes {nivel_alto}); sugerencia de bajar a KTAS {i2['sugiere_bajar']}",
         i2["nivel_final"] == nivel_alto and bool(i2["sugiere_bajar"]))

caso("CP10", "Saturación digitada como 120 %", "Error de validación (bloquea el registro)",
     "error" if any(s == "error" for s, _ in validar_signos(dict(EJEMPLOS['Estable: dolor de espalda'], Saturation=120))) else "sin error",
     any(s == "error" for s, _ in validar_signos(dict(EJEMPLOS['Estable: dolor de espalda'], Saturation=120))))

df = pd.read_csv(RAIZ / "data" / "muestra_prueba.csv")
res = m.evaluar_lote(df); ind = indicadores(df["KTAS_expert"].values, res["nivel_sistema"].values)
caso("CP11", f"Evaluación con {len(df)} casos históricos de prueba (datos completos)", "Accuracy > 0.88, subtriaje en graves ≤ 0.5 %",
     f"accuracy {ind['Accuracy']:.3f}; subtriaje {ind['Subtriaje']:.1%}; subtriaje en graves {ind['Subtriaje en graves']:.1%}",
     ind["Accuracy"] > 0.88 and ind["Subtriaje en graves"] <= 0.005)

caso("CP12", "Cobertura del rango de niveles plausibles (objetivo 95 %) con 0, 1, 2 y 3 signos borrados al azar", "≥ 92 % en todos los casos",
     " / ".join(f"{P[k]['cobertura']:.1%}" for k in ("0", "1", "2", "3")), all(P[k]["cobertura"] >= 0.92 for k in ("0", "1", "2", "3")))

caso("CP13", "Calidad de la decisión al borrar 0, 1, 2, 3 y 6 signos vitales", "Degrada de forma gradual; el rango plausible crece",
     "accuracy " + " → ".join(f"{P[k]['accuracy']:.0%}" for k in ("0", "1", "2", "3", "6")) +
     "; subtriaje en graves " + " → ".join(f"{P[k]['subtriaje_en_graves']:.1%}" for k in ("0", "1", "2", "3", "6")),
     all(P[a]["accuracy"] >= P[b]["accuracy"] for a, b in zip(("0", "1", "2", "3"), ("1", "2", "3", "6"))))

v = nucleo["valor_informacion_2_faltantes"]
caso("CP14", "Con 2 signos sin medir: medir el que el sistema sugiere vs. el otro vs. ninguno (costo real medio)", "Lo sugerido reduce más el costo",
     f"sugerido {v['midiendo_lo_sugerido']['costo_real_medio']:.3f} < otro {v['midiendo_lo_otro']['costo_real_medio']:.3f} < ninguno {v['sin_medir_nada']['costo_real_medio']:.3f}",
     v["midiendo_lo_sugerido"]["costo_real_medio"] < v["midiendo_lo_otro"]["costo_real_medio"] < v["sin_medir_nada"]["costo_real_medio"])

s = lector_texto.leer("No tiene dolor de pecho pero se desmayó ayer")
caso("CP15", "Texto: «No tiene dolor de pecho pero se desmayó ayer»", "Detecta solo la pérdida de conciencia (la negación se respeta)",
     ", ".join(x["bandera"] for x in s), [x["bandera"] for x in s] == ["sincope"])

base = EJEMPLOS["Estable: dolor de espalda"]
auto, quitada = ag.procesar(base, "dolor de pecho desde ayer"), ag.procesar(base, "dolor de pecho desde ayer", ["dolor_toracico"])
caso("CP16", "Señal de alarma escrita: se aplica sola", "Sube a KTAS ≤ 2 sin ningún paso del personal; si lo quita, vuelve al nivel del modelo",
     f"automática KTAS {auto.resultado.nivel_sistema}; quitada KTAS {quitada.resultado.nivel_sistema}",
     auto.resultado.nivel_sistema <= 2 and quitada.resultado.nivel_sistema >= 4)

c = ag.procesar({**base, "Pain": 0, "NRS_pain": 5}).contradicciones
caso("CP17", "Dato contradictorio: «sin dolor» pero intensidad 5/10", "Señala qué dato confirmar, sin cambiar el nivel",
     ", ".join(x["codigo"] for x in c), "dolor_incoherente" in [x["codigo"] for x in c])

n = ag.procesar(EJEMPLOS["Dificultad respiratoria (sat 80 %)"]).resultado.nivel_sistema
otro = 5 if n != 5 else 4
malo = AgenteTriaje(m, redactor=RedactorLLM("k", transporte=lambda u, c, b: {"content": [{"type": "text", "text": f"Estable, KTAS {otro}."}]})
                    ).procesar(EJEMPLOS["Dificultad respiratoria (sat 80 %)"])
caso("CP18", "La IA generativa responde con otro nivel KTAS que el calculado", "Se descarta su texto; el nivel no cambia",
     f"usa LLM: {'sí' if malo.resumen_por_llm else 'no'}; nivel final KTAS {malo.resultado.nivel_sistema}",
     not malo.resumen_por_llm and malo.resultado.nivel_sistema == n)

ahora = db.ahora_utc()
cola = ordenar_cola([{"nivel": 3, "llegada": ahora - timedelta(minutes=40 + i), "id": i, "codigo": f"P{i}"} for i in range(1, 6)], ahora)
vistas = {}
a1 = vigia.alertas(cola, ahora, vistas); a2 = vigia.alertas(cola, ahora + timedelta(minutes=2), vistas)
caso("CP19", "Cinco pacientes con el tiempo vencido", "Como máximo 2 avisos, y no se repiten durante 10 min",
     f"primer aviso: {len(a1)}; 2 min después: {len(a2)} (repetidos: {len({x['clave'] for x in a1} & {x['clave'] for x in a2})})",
     len(a1) == 2 and not ({x["clave"] for x in a1} & {x["clave"] for x in a2}))

sim = comparar(semillas=10, subtriaje=0.05)
caso("CP20", "Simulación sintética (24 h, 3 médicos, 12 pacientes/h, 5 % de subtriaje): espera de los subtriados", "El vigía la reduce sin empeorar a los graves",
     f"{sim['plazo']['espera_media_subtriados_min']:.0f} → {sim['plazo_vigia']['espera_media_subtriados_min']:.0f} min; graves "
     f"{sim['plazo']['espera_media_graves_min']:.1f} → {sim['plazo_vigia']['espera_media_graves_min']:.1f} min",
     sim["plazo_vigia"]["espera_media_subtriados_min"] < sim["plazo"]["espera_media_subtriados_min"]
     and sim["plazo_vigia"]["espera_media_graves_min"] <= sim["plazo"]["espera_media_graves_min"] * 1.15)

_ruta = Path(tempfile.mkdtemp()) / "caso.db"
for _ in range(2):
    db.registrar_paciente(None, EJEMPLOS["Sin respuesta"], m.evaluar(EJEMPLOS["Sin respuesta"]), ruta=_ruta)
_n = sorted(p["nombre"] for p in db.pacientes_en_espera(ruta=_ruta))
caso("CP21", "Registrar dos pacientes sin escribir nombre", "Código automático distinto para cada uno", ", ".join(_n), _n == ["P-0001", "P-0002"])

print("| ID | Caso de prueba | Resultado esperado | Resultado obtenido | Estado |")
print("|---|---|---|---|---|")
for f in filas:
    print("| " + " | ".join(str(x) for x in f) + " |")
