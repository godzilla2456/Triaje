"""Pruebas de validación de datos de ingreso, preprocesamiento, explicabilidad y evaluación."""
import numpy as np
import pandas as pd
import pytest

from src.evaluacion import comparar_sistemas, indicadores, matriz
from src.explicabilidad import Explicador
from src.preprocesamiento import clasificar_complaint, validar_signos


def severidades(d):
    return {s for s, _ in validar_signos(d)}


def test_datos_normales_sin_mensajes(ejemplos):
    assert validar_signos(ejemplos["Estable: dolor de espalda"]) == []


def test_valor_imposible_es_error(ejemplos):
    d = {**ejemplos["Estable: dolor de espalda"], "Saturation": 120}
    assert "error" in severidades(d)


def test_saturacion_muy_baja_no_bloquea_el_registro(ejemplos):
    # SpO2 20 % es posible en un paciente crítico: no se bloquea, se avisa y las reglas lo elevan.
    d = {**ejemplos["Estable: dolor de espalda"], "Saturation": 20}
    assert severidades(d) == {"aviso"}


def test_falta_un_signo_vital_no_es_error(ejemplos):
    """El sistema trabaja con lo que haya: un signo no medido no bloquea ni genera avisos."""
    d = {**ejemplos["Estable: dolor de espalda"], "HR": None, "Saturation": float("nan")}
    assert validar_signos(d) == []


def test_diastolica_mayor_que_sistolica_es_error(ejemplos):
    d = {**ejemplos["Estable: dolor de espalda"], "SBP": 80, "DBP": 90}
    assert "error" in severidades(d)


def test_valor_raro_pero_posible_es_aviso(ejemplos):
    d = {**ejemplos["Dificultad respiratoria (sat 80 %)"], "Saturation": 65}
    assert severidades(d) == {"aviso"}


def test_menor_de_16_genera_aviso(ejemplos):
    assert "aviso" in severidades({**ejemplos["Estable: dolor de espalda"], "Age": 10})


@pytest.mark.parametrize("texto, cat", [
    ("chest pain", "dolor_toracico"), ("Dyspnea", "respiratorio"), ("headache", "cefalea"),
    ("xyzzy", "otro"), ("abd pain ?", "dato_corrupto"),
])
def test_clasificacion_de_motivo(texto, cat):
    assert clasificar_complaint(texto) == cat


def test_explicacion_shap_es_consistente_con_el_modelo(modelo, ejemplos):
    d = ejemplos["Dificultad respiratoria (sat 80 %)"]
    x = modelo._a_matriz(pd.DataFrame([d])[modelo.columnas])
    exp = Explicador(modelo.rf).explicar(x, d, "respiratorio")
    pr = modelo.rf.predict_proba(x)[0]            # SHAP explica al Random Forest
    assert exp["prob_grave"] == pytest.approx(pr[0] + pr[1], abs=1e-6)   # SHAP es aditivo
    assert any(f["variable"] == "Saturation" for f in exp["sube"])


def test_indicadores_subtriaje_y_sobretriaje():
    real = np.array([1, 2, 3, 4, 5]); pred = np.array([2, 2, 2, 5, 5])
    r = indicadores(real, pred)
    assert r["Subtriaje"] == pytest.approx(2 / 5) and r["Sobretriaje"] == pytest.approx(1 / 5)
    assert r["Graves detectados"] == 1.0 and r["Subtriaje en graves"] == pytest.approx(0.5)


def test_matriz_de_confusion_normalizada_suma_1_por_fila():
    m = matriz([1, 1, 2, 3, 4, 5], [1, 2, 2, 3, 4, 4])
    assert np.allclose(m.sum(axis=1), 1)


def test_comparativa_incluye_los_cuatro_enfoques(modelo):
    df = pd.read_csv("data/muestra_prueba.csv").head(200)
    tabla = comparar_sistemas(modelo.evaluar_lote(df), df["KTAS_expert"].values)
    assert len(tabla) == 4
    assert tabla.loc["Solo modelo", "Accuracy"] > tabla.loc["Línea base (siempre la clase más frecuente)", "Accuracy"]
