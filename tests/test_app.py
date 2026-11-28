"""Pruebas de la app Streamlit: vista de producción (por defecto) y vista técnica (?modo=tecnico)."""
from pathlib import Path

import re

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def nuevo(tmp_path, monkeypatch, tecnico=False, demo="0"):
    monkeypatch.setenv("TRIAJE_DB", str(tmp_path / "app.db"))
    monkeypatch.setenv("TRIAJE_DEMO_AUTO", demo)
    at = AppTest.from_file(APP, default_timeout=120)
    if tecnico:
        at.query_params["modo"] = "tecnico"
    return at.run()


@pytest.fixture()
def produccion(tmp_path, monkeypatch):
    return nuevo(tmp_path, monkeypatch)


@pytest.fixture()
def app(tmp_path, monkeypatch):
    return nuevo(tmp_path, monkeypatch, tecnico=True)


def sin_errores(at):
    assert not at.exception, [e.value for e in at.exception]


def textos(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]
                    + [w.value for w in at.warning] + [e.value for e in at.error] + [t.value for t in at.title]
                    + [h.value for h in at.header])


def boton(at, etiqueta):
    return [b for b in at.button if b.label == etiqueta][0]


def con_motivo(at, motivo="dolor_musculoesqueletico"):
    """El formulario arranca sin motivo (y sin nivel); el personal lo elige primero."""
    if at.selectbox(key="f_motivo").value != motivo:
        at.selectbox(key="f_motivo").select(motivo)
    return at.run()


def llenar_signos(at, **kw):
    con_motivo(at)
    base = {"f_sbp": 118, "f_dbp": 76, "f_hr": 82, "f_rr": 16, "f_bt": 36.5, "f_sat": 98}
    base.update(kw)
    for k, v in base.items():
        at.number_input(key=k).set_value(v)
    return at.run()


# ----------------------------------------------------------------------------- vista técnica
def test_las_pantallas_cargan(app):
    sin_errores(app)
    for pantalla in ["Triaje del paciente", "Cola de atención", "Métricas y simulación"]:
        app.session_state["pagina"] = pantalla
        app.run()
        sin_errores(app)


def test_el_resultado_aparece_en_vivo_sin_signos_vitales(app):
    """Elegido el motivo, sin signos vitales ya hay un nivel provisional, y dice qué medir (vista técnica)."""
    con_motivo(app)
    assert "KTAS" in textos(app)
    assert "Sin medir" in textos(app)


def test_el_nivel_cambia_al_anotar_un_signo_critico(app):
    con_motivo(app)
    antes = textos(app)
    app.number_input(key="f_sat").set_value(80).run()
    sin_errores(app)
    t = textos(app)
    assert "saturación < 90 %" in t and t != antes


def test_flujo_evaluar_registrar_y_ver_en_cola(app):
    app.selectbox(key="ejemplo").select("Dificultad respiratoria (sat 80 %)").run()
    sin_errores(app)
    assert "KTAS 1" in textos(app) or "KTAS 2" in textos(app)
    app.text_input(key="f_nombre").input("Paciente 010").run()
    boton(app, "Registrar paciente").click().run()
    sin_errores(app)
    assert app.session_state["pagina"] == "Cola de atención"
    assert any("Paciente 010" in m.value for m in app.markdown)


def test_registrar_sin_nombre_asigna_codigo_automatico(app):
    app.selectbox(key="ejemplo").select("Estable: dolor de espalda").run()
    boton(app, "Registrar paciente").click().run()
    sin_errores(app)
    assert any("P-0001" in i.value for i in app.info)


def test_texto_con_senal_de_alarma_sube_el_nivel_solo_y_se_puede_quitar(app):
    app.selectbox(key="ejemplo").select("Estable: dolor de espalda").run()
    app.text_input(key="f_texto").input("dolor de pecho desde ayer").run()
    sin_errores(app)
    assert "KTAS 2" in textos(app)                                   # se aplica sin tocar nada
    assert app.checkbox(key="flag_dolor_toracico").value is True
    app.checkbox(key="flag_dolor_toracico").uncheck().run()          # falso positivo: el personal la quita
    assert "KTAS 4" in textos(app) or "KTAS 5" in textos(app)


def test_texto_con_negacion_no_propone_nada(app):
    app.text_input(key="f_texto").input("sin dolor de pecho").run()
    assert not [c for c in app.checkbox if c.key.startswith("flag_")]


def test_contradiccion_se_senala_en_pantalla(app):
    con_motivo(app)
    app.number_input(key="f_sat").set_value(80).run()
    sin_errores(app)
    assert "sensor" in textos(app)                 # alerta con saturación < 85 %: confirmar que el sensor esté bien colocado


def test_casos_de_ejemplo_llenan_la_cola(app):
    [b for b in app.sidebar.button if b.label.startswith("Cargar casos")][0].click().run()
    sin_errores(app)
    assert dict((m.label, m.value) for m in app.metric)["En espera"] == "7"


def test_la_vista_tecnica_muestra_el_razonamiento(app):
    con_motivo(app)
    assert any("Razonamiento" in e.label for e in app.expander)


def test_cola_con_propuesta_de_subida_muestra_confirmar_o_rechazar(app):
    [b for b in app.sidebar.button if b.label.startswith("Cargar casos")][0].click().run()
    from src import db
    from src.demo import EJEMPLOS
    from src.modelo import ModeloTriaje
    m = ModeloTriaje()
    pid = db.pacientes_en_espera()[-1]["id"]
    leve = EJEMPLOS["Estable: dolor de espalda"]
    pid = db.registrar_paciente("Paciente X", leve, m.evaluar(leve))
    grave = EJEMPLOS["Dificultad respiratoria (sat 80 %)"]
    db.reevaluar(pid, grave, m.evaluar(grave))
    app.session_state["pagina"] = "Cola de atención"
    app.run()
    sin_errores(app)
    assert any(b.label == "Confirmar" for b in app.button) and any(b.label == "Rechazar" for b in app.button)


def test_la_cola_vacia_se_llena_sola_con_casos_de_demostracion(tmp_path, monkeypatch):
    at = nuevo(tmp_path, monkeypatch, demo="1")
    sin_errores(at)
    at.session_state["pagina"] = "Cola de atención"
    at.run()
    assert dict((m.label, m.value) for m in at.metric)["En espera"] == "7"


# ----------------------------------------------------------------------------- vista de producción
def test_vista_de_produccion_es_limpia(produccion):
    sin_errores(produccion)
    assert list(produccion.radio[0].options) == ["Triaje del paciente", "Cola de atención"]
    assert [x.value for x in produccion.title] == ["Triaje · Urgencias"]
    t = textos(produccion)
    for prohibido in ("Triaje IA", "Transformer", "SQLite", "Demo", "ficticios", "responsabilidad final",
                      "Random Forest", "revisión humana", "duda", "SHAP", "Razonamiento"):
        assert prohibido not in t, prohibido
    assert "Ingrese los datos del paciente para obtener el nivel KTAS sugerido." in t


def test_vista_de_produccion_evalua_y_registra_sin_paneles_tecnicos(produccion):
    llenar_signos(produccion)
    sin_errores(produccion)
    t = textos(produccion)
    assert "KTAS" in t
    for prohibido in ("Opiniones de la IA", "SHAP", "Ajuste del personal", "agente", "Resumen para el personal", "Razonamiento"):
        assert prohibido not in t, prohibido
    boton(produccion, "Registrar paciente").click().run()
    sin_errores(produccion)
    assert produccion.session_state["pagina"] == "Cola de atención"


def test_el_formulario_queda_limpio_despues_de_registrar(produccion):
    llenar_signos(produccion)
    boton(produccion, "Registrar paciente").click().run()
    produccion.session_state["pagina"] = "Triaje del paciente"
    produccion.run()
    sin_errores(produccion)
    assert produccion.number_input(key="f_sat").value is None


def test_produccion_no_muestra_mensajes_de_calidad_de_datos_ni_de_que_medir(produccion):
    """Al personal solo le interesa ingresar y ver el resultado: sin avisos de 'valor extremo', 'mida primero' ni 'sin medir'."""
    con_motivo(produccion)
    t = textos(produccion)                                   # sin signos vitales
    for prohibido in ("Sin medir", "mida primero", "afina el nivel"):
        assert prohibido not in t, prohibido
    produccion.number_input(key="f_sat").set_value(67).run()   # valor extremo: ya no avisa, y el resultado sigue apareciendo
    sin_errores(produccion)
    t = textos(produccion)
    for prohibido in ("valor extremo", "Confirme que está bien digitado", "mida primero", "Sin medir"):
        assert prohibido not in t, prohibido
    assert "KTAS 1" in t and "saturación < 90 %" in t


def test_al_entrar_no_se_muestra_ningun_nivel(produccion):
    """Sin ningún dato ingresado no hay resultado: ni KTAS ni alertas hasta elegir el motivo de consulta."""
    assert not re.search(r"KTAS \d", textos(produccion))
    assert not produccion.error and not produccion.warning
    assert not [b for b in produccion.button if b.label == "Registrar paciente"]
    produccion.number_input(key="f_sat").set_value(80).run()      # solo signos, sin motivo: tampoco
    assert not re.search(r"KTAS \d", textos(produccion))
    con_motivo(produccion)
    assert "KTAS 1" in textos(produccion)


def test_vista_tecnica_senala_caso_atipico_sin_cambiar_el_nivel(app):
    con_motivo(app)
    for k, v in dict(f_sbp=34, f_dbp=31, f_hr=76, f_rr=45, f_bt=40.0, f_sat=80).items():
        app.number_input(key=k).set_value(v)
    app.run(); sin_errores(app)
    t = textos(app)
    assert "Caso atípico" in t and "No cambia el nivel" in t and "KTAS 1" in t


def test_produccion_no_menciona_casos_atipicos(produccion):
    con_motivo(produccion)
    for k, v in dict(f_sbp=34, f_dbp=31, f_hr=76, f_rr=45, f_bt=40.0, f_sat=80).items():
        produccion.number_input(key=k).set_value(v)
    produccion.run(); sin_errores(produccion)
    assert "atípico" not in textos(produccion).lower()
