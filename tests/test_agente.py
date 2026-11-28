"""Pruebas del agente: lector de texto, consistencia, vigía, autonomía asimétrica, IA generativa y simulación Monte Carlo."""
from datetime import timedelta

import numpy as np
import pytest

from src import consistencia, db, lector_texto, vigia
from src.agente import AgenteTriaje, RedactorLLM, resumen_plantilla, valida_redaccion
from src.cola import ordenar_cola
from src.simulacion_montecarlo import comparar


# ----------------------------------------------------------------------------- lector de texto
@pytest.mark.parametrize("texto, esperado", [
    ("Dolor de pecho desde ayer", {"dolor_toracico"}),
    ("No tiene dolor de pecho, sin dificultad para respirar", set()),
    ("Se desmayó en la calle", {"sincope"}),
    ("Niega falta de aire pero tuvo una convulsión", {"convulsion"}),
    ("accidente de moto, sangrado abundante en pierna", {"trauma_grave", "sangrado_importante"}),
    ("dolor de cabeza leve", set()), ("", set()),
])
def test_lector_detecta_senales_y_respeta_negaciones(texto, esperado):
    assert {b["bandera"] for b in lector_texto.leer(texto)} == esperado


def test_extractor_llm_descarta_lo_que_no_esta_en_el_catalogo_ni_en_el_texto():
    def transporte(url, cab, cuerpo):
        return {"content": [{"type": "text", "text": '{"senales":[{"bandera":"convulsion","cita":"convulsionó"},'
                                                     '{"bandera":"inventada","cita":"x"},{"bandera":"sincope","cita":"se desmayó"}]}'}]}
    out = lector_texto.extraer_con_llm("el paciente convulsionó ayer", transporte)
    assert [s["bandera"] for s in out] == ["convulsion"]            # sincope: la cita no está en el texto


def test_extractor_llm_con_error_devuelve_vacio():
    def falla(*a):
        raise TimeoutError()
    assert lector_texto.extraer_con_llm("dolor de pecho", falla) == []


# ----------------------------------------------------------------------------- consistencia
def test_consistencia_detecta_contradicciones_y_ignora_lo_no_medido(ejemplos):
    d = {**ejemplos["Estable: dolor de espalda"], "Pain": 0, "NRS_pain": 5}
    assert "dolor_incoherente" in [c["codigo"] for c in consistencia.verificar(d)]
    assert consistencia.verificar(ejemplos["Estable: dolor de espalda"]) == []
    vacio = {**ejemplos["Estable: dolor de espalda"], **{c: np.nan for c in ("SBP", "HR", "Saturation")}}
    assert consistencia.verificar(vacio) == []
    shock = {**ejemplos["Estable: dolor de espalda"], "HR": 130, "SBP": 100}
    assert "indice_shock" in [c["codigo"] for c in consistencia.verificar(shock)]


# ----------------------------------------------------------------------------- agente
@pytest.fixture()
def agente(modelo):
    return AgenteTriaje(modelo)


def test_agente_orquesta_los_pasos_y_respeta_las_reglas(agente, ejemplos):
    inf = agente.procesar(ejemplos["Dificultad respiratoria (sat 80 %)"])
    assert inf.resultado.nivel_sistema <= 2
    assert [p.herramienta for p in inf.pasos] == ["leer_texto", "verificar_consistencia", "estimar", "detectar_atipicos", "valor_informacion", "redactar_resumen"]
    assert f"KTAS {inf.resultado.nivel_sistema}" in inf.resumen and not inf.resumen_por_llm


def test_agente_rechaza_signos_vitales_imposibles(agente, ejemplos):
    d = {**ejemplos["Estable: dolor de espalda"], "Saturation": 120}
    with pytest.raises(ValueError):
        agente.procesar(d)


def test_agente_trabaja_con_signos_faltantes_y_dice_que_medir(agente, ejemplos):
    d = {**ejemplos["Dificultad respiratoria (sat 80 %)"], "Saturation": np.nan, "RR": np.nan, "HR": np.nan}
    inf = agente.procesar(d)
    assert len(inf.resultado.faltantes) == 3
    assert "No medido" in inf.resumen


def test_senal_del_texto_se_aplica_sola_y_se_puede_quitar(agente, ejemplos):
    d = ejemplos["Estable: dolor de espalda"]
    auto = agente.procesar(d, "dolor de pecho desde ayer")
    quitada = agente.procesar(d, "dolor de pecho desde ayer", ["dolor_toracico"])
    assert auto.banderas_aplicadas == ["dolor_toracico"] and auto.resultado.nivel_sistema == 2 and 2 in auto.resultado.conjunto
    assert sum(auto.resultado.probabilidades) == pytest.approx(1.0)
    assert quitada.banderas_aplicadas == [] and quitada.resultado.nivel_sistema >= 4     # falso positivo corregido por el personal


def test_senal_negada_no_se_aplica(agente, ejemplos):
    inf = agente.procesar(ejemplos["Estable: dolor de espalda"], "sin dolor de pecho")
    assert inf.banderas == [] and inf.banderas_aplicadas == [] and inf.resultado.nivel_sistema >= 4


def test_resumen_no_incluye_nombre_ni_texto_libre(agente, ejemplos):
    d = ejemplos["Estable: dolor de espalda"]
    inf = agente.procesar(d, "Juan Pérez refiere dolor")
    assert "Juan" not in inf.resumen and "años" in inf.resumen


# ----------------------------------------------------------------------------- IA generativa (salvaguardas)
def _transporte(texto, guardar=None):
    def f(url, cabeceras, cuerpo):
        if guardar is not None:
            guardar.append((url, cabeceras, cuerpo))
        return {"content": [{"type": "text", "text": texto}]}
    return f


def test_llm_valido_reemplaza_la_plantilla(modelo, ejemplos):
    d = ejemplos["Dificultad respiratoria (sat 80 %)"]
    nivel = modelo.evaluar(d).nivel_sistema
    enviados = []
    inf = AgenteTriaje(modelo, redactor=RedactorLLM("clave", transporte=_transporte(f"Paciente grave, KTAS {nivel}.", enviados))).procesar(d)
    assert inf.resumen_por_llm and inf.resultado.nivel_sistema == nivel
    url, cab, cuerpo = enviados[0]
    assert url.startswith("https://api.anthropic.com/") and "no cambies el nivel" in cuerpo["messages"][0]["content"].lower()


def test_llm_que_cambia_el_nivel_se_descarta(modelo, ejemplos):
    d = ejemplos["Dificultad respiratoria (sat 80 %)"]
    nivel = modelo.evaluar(d).nivel_sistema
    otro = 5 if nivel != 5 else 4
    inf = AgenteTriaje(modelo, redactor=RedactorLLM("k", transporte=_transporte(f"Todo bien, KTAS {otro}."))).procesar(d)
    assert not inf.resumen_por_llm and f"KTAS {nivel}" in inf.resumen


def test_llm_con_error_cae_a_la_plantilla(modelo, ejemplos):
    def falla(*a):
        raise TimeoutError("sin red")
    inf = AgenteTriaje(modelo, redactor=RedactorLLM("k", transporte=falla)).procesar(ejemplos["Sin respuesta"])
    assert not inf.resumen_por_llm and inf.resumen


def test_valida_redaccion():
    assert valida_redaccion("Atender como KTAS 2 de inmediato.", 2)
    assert not valida_redaccion("", 2) and not valida_redaccion("Sin nivel.", 2)
    assert not valida_redaccion("KTAS 2 pero también KTAS 3.", 2)


# ----------------------------------------------------------------------------- vigía y autonomía
def test_plazo_efectivo_se_acorta_con_riesgo_de_subtriaje_con_tope():
    assert vigia.plazo_efectivo(3, None) == 30
    assert vigia.plazo_efectivo(3, [0.1, 0.1, 0.8, 0, 0]) == pytest.approx(30 * 0.8)
    assert vigia.plazo_efectivo(4, [0.9, 0.1, 0, 0, 0]) == pytest.approx(60 * 0.5)      # tope: nunca menos de la mitad
    assert vigia.plazo_efectivo(1, [0, 1, 0, 0, 0]) == 0


def test_autonomia_asimetrica():
    assert vigia.decision_autonomia(3, 2) == "aplicar_provisional"
    assert vigia.decision_autonomia(2, 3) == "solo_informar"
    assert vigia.decision_autonomia(3, 3) == "sin_cambio"


def _p(nivel, minutos, ahora, **kw):
    return {"nivel": nivel, "llegada": ahora - timedelta(minutes=minutos), "id": kw.pop("id", nivel), "codigo": f"P{nivel}{minutos}", **kw}


def test_cola_ordena_por_plazo_efectivo_dentro_de_los_niveles_3_a_5():
    ahora = db.ahora_utc()
    a = _p(3, 5, ahora, id=1, probabilidades=[0.0, 0.5, 0.5, 0, 0])      # plazo 15 min → restante 10
    b = _p(3, 12, ahora, id=2, probabilidades=[0, 0, 1.0, 0, 0])         # plazo 30 → restante 18
    cola = ordenar_cola([b, a], ahora)
    assert [p["id"] for p in cola] == [1, 2]


def test_ktas_1_y_2_siempre_primero():
    ahora = db.ahora_utc()
    cola = ordenar_cola([_p(4, 300, ahora, id=1), _p(2, 1, ahora, id=2), _p(1, 0, ahora, id=3)], ahora)
    assert [p["id"] for p in cola] == [3, 2, 1]


def test_alertas_maximo_dos_y_con_enfriamiento():
    ahora = db.ahora_utc()
    cola = ordenar_cola([_p(3, 40 + i, ahora, id=i) for i in range(1, 6)], ahora)
    vistas = {}
    a1 = vigia.alertas(cola, ahora, vistas)
    assert len(a1) == vigia.MAX_ALERTAS
    a2 = vigia.alertas(cola, ahora + timedelta(minutes=2), vistas)
    assert not {x["clave"] for x in a1} & {x["clave"] for x in a2}          # no repite dentro del enfriamiento
    a3 = vigia.alertas(cola, ahora + timedelta(minutes=vigia.ENFRIAMIENTO_MIN + 1), vistas)
    assert a3


# ----------------------------------------------------------------------------- base de datos: propuestas provisionales
def test_el_sistema_sube_provisionalmente_y_nunca_baja_solo(modelo, ejemplos, ruta_db):
    leve, grave = ejemplos["Estable: dolor de espalda"], ejemplos["Dificultad respiratoria (sat 80 %)"]
    pid = db.registrar_paciente(None, leve, modelo.evaluar(leve), ruta=ruta_db)
    inicial = db.pacientes_en_espera(ruta=ruta_db)[0]["nivel"]
    info = db.reevaluar(pid, grave, modelo.evaluar(grave), ruta=ruta_db)
    assert info["propuesta"] and info["nivel_final"] < inicial                   # sube provisionalmente
    p = db.pacientes_en_espera(ruta=ruta_db)[0]
    assert p["propuesta_pendiente"] == info["nivel_final"]
    assert db.resolver_propuesta(pid, False, ruta=ruta_db)["nivel_final"] == inicial       # rechazar restituye
    # mejora: el sistema solo sugiere, el nivel vigente no cambia
    db.reevaluar(pid, grave, modelo.evaluar(grave), ruta=ruta_db)
    db.resolver_propuesta(pid, True, ruta=ruta_db)
    nivel_alto = db.pacientes_en_espera(ruta=ruta_db)[0]["nivel"]
    info2 = db.reevaluar(pid, leve, modelo.evaluar(leve), ruta=ruta_db)
    assert info2["nivel_final"] == nivel_alto and info2["sugiere_bajar"] >= 4
    assert db.resolver_propuesta(pid, True, ruta=ruta_db)["nivel_final"] == info2["sugiere_bajar"]


def test_se_guarda_y_recupera_un_paciente_con_signos_faltantes(modelo, ejemplos, ruta_db):
    d = {**ejemplos["Dolor torácico en adulto mayor"], "Saturation": np.nan, "SBP": np.nan}
    pid = db.registrar_paciente(None, d, modelo.evaluar(d), ruta=ruta_db, extra={"banderas": ["dolor_toracico"]})
    p = db.pacientes_en_espera(ruta=ruta_db)[0]
    assert np.isnan(p["datos"]["Saturation"]) and p["faltantes"] == ["SBP", "Saturation"] and p["extra"]["banderas"] == ["dolor_toracico"]


# ----------------------------------------------------------------------------- simulación Monte Carlo (sintética)
def test_montecarlo_el_vigia_reduce_la_espera_de_subtriados_sin_perjudicar_a_los_graves():
    r = comparar(semillas=8, subtriaje=0.05)
    assert r["plazo_vigia"]["espera_media_subtriados_min"] < r["plazo"]["espera_media_subtriados_min"]
    assert r["plazo_vigia"]["espera_media_graves_min"] <= r["plazo"]["espera_media_graves_min"] * 1.15
    assert r["plazo"]["espera_media_graves_min"] < r["llegada"]["espera_media_graves_min"]       # priorizar ayuda a los graves


# ----------------------------------------------------------------------------- encoder del motivo (opcional)
@pytest.fixture(scope="module")
def sugeridor():
    """Sustituto sin descargas (TF-IDF de caracteres) para probar la lógica; el Transformer real se evalúa en el notebook."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from src.encoder_motivo import REFERENCIA, SugeridorMotivo
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit([f for v in REFERENCIA.values() for f in v])
    return SugeridorMotivo(codificador=lambda fr: tf.transform(fr).toarray(), margen=0.10)


def test_sugeridor_propone_con_margen_y_se_abstiene_sin_el(sugeridor):
    s = sugeridor.sugerir("dolor precordial")
    assert s and s["categoria"] == "dolor_toracico" and s["margen"] >= 0.10
    assert sugeridor.sugerir("") is None and sugeridor.sugerir(None) is None and sugeridor.sugerir("zzzzqqq xx") is None


def test_sin_encoder_el_sistema_funciona_igual(modelo, ejemplos):
    inf = AgenteTriaje(modelo, sugeridor=None).procesar(ejemplos["Estable: dolor de espalda"], "dolor precordial")
    assert inf.motivo_sugerido is None and not inf.motivo_sugerido_subio


def test_motivo_sugerido_por_el_texto_solo_sube_el_nivel(modelo, ejemplos, sugeridor):
    ag = AgenteTriaje(modelo, sugeridor=sugeridor)
    base = AgenteTriaje(modelo).procesar(ejemplos["Estable: dolor de espalda"], "dolor precordial")
    con = ag.procesar(ejemplos["Estable: dolor de espalda"], "dolor precordial")
    assert con.motivo_sugerido["categoria"] == "dolor_toracico"
    assert con.resultado.nivel_sistema <= base.resultado.nivel_sistema               # nunca más leve
    assert con.motivo_sugerido_subio and con.resultado.nivel_sistema == 2            # dolor torácico en un paciente "estable" sube
    assert any("motivo sugerido por el texto" in m for m in con.resultado.motivos_reglas)
    # nunca baja: paciente grave (sat 80 %) con un texto que sugiere un motivo leve
    grave = ejemplos["Dificultad respiratoria (sat 80 %)"]
    sin = AgenteTriaje(modelo).procesar(grave, "dolor lumbar")
    leve = ag.procesar(grave, "dolor lumbar")
    assert leve.motivo_sugerido and leve.resultado.nivel_sistema == sin.resultado.nivel_sistema and not leve.motivo_sugerido_subio


def test_motivo_sugerido_se_puede_quitar(modelo, ejemplos, sugeridor):
    d = ejemplos["Estable: dolor de espalda"]
    ag = AgenteTriaje(modelo, sugeridor=sugeridor)
    quitado = ag.procesar(d, "dolor precordial", ["motivo_texto"])
    base = AgenteTriaje(modelo).procesar(d, "dolor precordial")
    assert not quitado.motivo_sugerido_subio and quitado.resultado.nivel_sistema == base.resultado.nivel_sistema


# ----------------------------------------------------------------------------- detector de atípicos (no supervisado)
HABITUAL = dict(Age=40, SBP=120, DBP=80, HR=80, RR=18, BT=36.6, Saturation=98, NRS_pain=0, Mental=1)


def test_detector_marca_combinaciones_raras_y_no_lo_habitual():
    from src.anomalias import DetectorAtipicos, RAIZ
    d = DetectorAtipicos.cargar(RAIZ / "models" / "detector_atipicos.joblib")
    assert not d.evaluar(HABITUAL)["atipico"]
    raro = d.evaluar({**HABITUAL, "SBP": 34, "DBP": 31, "RR": 45, "BT": 40, "Saturation": 80, "Mental": 3})
    assert raro["atipico"] and raro["variables"]
    sin_datos = d.evaluar({**HABITUAL, **{k: None for k in ("SBP", "DBP", "HR", "RR", "BT", "Saturation")}})
    assert not sin_datos["atipico"]                       # que falten signos no hace atípico al paciente


def test_detector_marca_alrededor_del_2_por_ciento_de_lo_entrenado():
    import json
    from src.anomalias import RAIZ
    m = json.loads((RAIZ / "models" / "metricas_atipicos.json").read_text(encoding="utf-8"))
    assert 1.5 <= m["pct_marcado_en_entrenamiento"] <= 2.6 and m["n_entrenamiento"] > 4000


def test_atipico_no_cambia_el_nivel_y_queda_en_el_resultado(modelo, ejemplos):
    d = dict(ejemplos["Estable: dolor de espalda"])
    d.update(SBP=34, DBP=31, RR=45, BT=40.0, Saturation=80, Mental=3)
    r = modelo.evaluar(d)
    assert r.atipico and r.atipico["atipico"] and r.versiones.get("detector")
    modelo_sin = type(modelo).__new__(type(modelo)); modelo_sin.__dict__.update(modelo.__dict__); modelo_sin.detector = None
    assert modelo_sin.evaluar(d).nivel_sistema == r.nivel_sistema and modelo_sin.evaluar(d).atipico is None
    inf = AgenteTriaje(modelo).procesar(d)
    assert any(p.herramienta == "detectar_atipicos" for p in inf.pasos)
