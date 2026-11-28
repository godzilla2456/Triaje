"""Pruebas del núcleo: reglas clínicas, decisión por costos, datos faltantes, rango plausible y valor de la información."""
import json
import time

import numpy as np
import pandas as pd
import pytest

from src.decision import conjunto_plausible, costo_esperado, decidir, grupo_faltantes, matriz_costos
from src.modelo import DIR_MODELOS, aplicar_reglas
from src.reglas import regla_nivel

BASE = {"Mental": 1, "Saturation": 98, "SBP": 120, "HR": 80, "RR": 16, "BT": 36.6}


# --- reglas clínicas (unitarias) -------------------------------------------------
@pytest.mark.parametrize("cambio, nivel", [
    ({"Mental": 4}, 1), ({"Mental": 3}, 1), ({"Saturation": 89}, 1), ({"Saturation": 91}, 2), ({"SBP": 85}, 2), ({"SBP": 90}, 2),
    ({"HR": 131}, 2), ({"HR": 40}, 2), ({"RR": 25}, 2), ({"RR": 8}, 2), ({"RR": 7}, 2),
    ({"BT": 38.5, "HR": 95, "RR": 22}, 2),
])
def test_cada_regla_se_activa(cambio, nivel):
    n, motivos = regla_nivel({**BASE, **cambio})
    assert n == nivel and len(motivos) >= 1


def test_signos_normales_no_activan_reglas():
    assert regla_nivel(BASE) == (5, [])


def test_valores_limite_no_activan():
    assert regla_nivel({**BASE, "Saturation": 92, "SBP": 91, "HR": 130, "RR": 24})[0] == 5
    assert regla_nivel({**BASE, "HR": 41, "RR": 9})[0] == 5


def test_fiebre_sola_no_activa_regla_pero_con_sirs_si():
    assert regla_nivel({**BASE, "BT": 40.0})[0] == 5                      # la fiebre aislada no es criterio de nivel 2 en KTAS/CTAS
    assert regla_nivel({**BASE, "BT": 38.4, "HR": 100, "RR": 24})[0] == 5   # por debajo de 38.5 no cumple
    n, m = regla_nivel({**BASE, "BT": 39.0, "HR": 100, "RR": 22})
    assert n == 2 and m == ["fiebre con signos de SIRS"]


def test_version_vectorizada_coincide_con_la_individual():
    from src.reglas import regla_nivel_lote
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"Mental": rng.integers(1, 5, 400), "Saturation": rng.integers(80, 101, 400).astype(float),
                       "SBP": rng.integers(70, 180, 400).astype(float), "HR": rng.integers(30, 160, 400).astype(float),
                       "RR": rng.integers(6, 32, 400).astype(float), "BT": rng.choice([36.5, 38.0, 38.5, 39.5], 400)})
    esperado = np.array([regla_nivel(r)[0] for _, r in df.iterrows()])
    assert (regla_nivel_lote(df) == esperado).all()


def test_todas_las_reglas_tienen_fuente():
    from src.reglas import FUENTES
    for _, motivos in [regla_nivel({**BASE, **c}) for c in ({"Mental": 4}, {"Mental": 3}, {"Saturation": 80}, {"Saturation": 91}, {"SBP": 80},
                                                              {"HR": 150}, {"RR": 30}, {"BT": 39, "HR": 100, "RR": 22})]:
        assert all(m in FUENTES and FUENTES[m]["fuente"] for m in motivos)


def test_reglas_toman_el_nivel_mas_grave():
    n, motivos = regla_nivel({**BASE, "Mental": 4, "Saturation": 80})
    assert n == 1 and len(motivos) == 2


def test_signo_no_medido_no_activa_ni_descarta_reglas():
    assert regla_nivel({**BASE, "Saturation": np.nan, "SBP": None}) == (5, [])
    n, _ = regla_nivel({**BASE, "Saturation": np.nan, "HR": 150})
    assert n == 2


# --- decisión por costos ---------------------------------------------------------
def test_decision_asimetrica_prefiere_no_subtriar_un_posible_grave():
    C = matriz_costos()
    p = np.array([0.0, 0.2, 0.8, 0.0, 0.0])
    assert decidir(p, C) == 2                                   # 20 % de ser KTAS 2 basta para subir
    assert decidir(np.array([0.0, 0.02, 0.98, 0, 0]), C) == 3   # 2 % no basta


def test_empate_de_costos_va_al_nivel_mas_grave():
    C = np.ones((5, 5)) - np.eye(5)
    assert decidir(np.array([0.5, 0, 0.5, 0, 0]), C) == 1


def test_costo_esperado_es_producto_probabilidades_por_matriz():
    C = matriz_costos()
    p = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
    assert costo_esperado(p, C).shape == (5,) and np.allclose(costo_esperado(p, C), p @ C)


def test_reglas_mueven_la_probabilidad_hacia_el_nivel_exigido():
    p = np.array([[0.0, 0.1, 0.5, 0.3, 0.1]])
    out = aplicar_reglas(p, np.array([2]))
    assert out.sum() == pytest.approx(1.0) and out[0, 2:].sum() == 0 and out[0, 1] == pytest.approx(1.0)
    assert aplicar_reglas(p, np.array([5]))[0] == pytest.approx(p[0])      # sin regla, sin cambios


def test_conjunto_plausible_incluye_el_nivel_decidido_y_el_mas_probable():
    p = np.array([0.0, 0.40, 0.55, 0.05, 0.0])
    c = conjunto_plausible(p, 0.5, 2)
    assert 2 in c and 3 in c
    assert conjunto_plausible(np.array([0, 0, 1.0, 0, 0]), 0.1, 3) == [3]


def test_grupos_de_datos_faltantes():
    assert (grupo_faltantes(0), grupo_faltantes(2), grupo_faltantes(4)) == ("0", "1-2", "3+")


# --- casos de la especificación del proyecto -------------------------------------
def test_saturacion_80_sale_ktas_2_o_mas_grave(modelo, ejemplos):
    d = ejemplos["Dificultad respiratoria (sat 80 %)"]
    assert d["Saturation"] == 80
    assert modelo.evaluar(d).nivel_sistema <= 2


def test_saturacion_baja_siempre_ktas_1_aunque_el_modelo_dude(modelo, ejemplos):
    r = modelo.evaluar(ejemplos["Dificultad respiratoria (sat 80 %)"])
    assert r.nivel_reglas == 1 and r.nivel_sistema == 1     # SpO2 < 90 % = nivel 1 (KTAS/CTAS)


def test_paciente_leve_con_signos_normales_no_sale_urgente(modelo, ejemplos):
    r = modelo.evaluar(ejemplos["Estable: dolor de espalda"])
    assert r.nivel_sistema >= 4 and r.nivel_reglas == 5


def test_no_responde_es_ktas_1(modelo, ejemplos):
    assert modelo.evaluar(ejemplos["Sin respuesta"]).nivel_sistema == 1


def test_hipotension_con_fiebre_es_grave(modelo, ejemplos):
    assert modelo.evaluar(ejemplos["Fiebre alta con hipotensión"]).nivel_sistema <= 2


def test_nivel_sistema_nunca_menos_grave_que_las_reglas(modelo, ejemplos):
    for d in ejemplos.values():
        r = modelo.evaluar(d)
        assert r.nivel_sistema <= r.nivel_reglas
        assert sum(r.probabilidades) == pytest.approx(1.0, abs=1e-6)


def test_el_conjunto_plausible_contiene_el_nivel_asignado(modelo, ejemplos):
    for d in ejemplos.values():
        r = modelo.evaluar(d)
        assert r.nivel_sistema in r.conjunto


# --- datos faltantes ---------------------------------------------------------------
def test_se_puede_evaluar_sin_ningun_signo_vital(modelo, ejemplos):
    d = {**ejemplos["Dolor torácico en adulto mayor"], **{c: np.nan for c in ("SBP", "DBP", "HR", "RR", "BT", "Saturation")}}
    r = modelo.evaluar(d)
    assert r.nivel_sistema in (1, 2, 3, 4, 5) and len(r.faltantes) == 6
    assert sum(r.probabilidades) == pytest.approx(1.0, abs=1e-6)


def test_con_menos_informacion_el_rango_plausible_es_mas_amplio(modelo, ejemplos):
    d = ejemplos["Cefalea leve"]
    completo = modelo.evaluar(d)
    vacio = modelo.evaluar({**d, **{c: np.nan for c in ("SBP", "DBP", "HR", "RR", "BT", "Saturation")}})
    assert len(vacio.conjunto) >= len(completo.conjunto)


def test_un_signo_faltante_no_dispara_la_regla_de_ese_signo(modelo, ejemplos):
    d = {**ejemplos["Estable: dolor de espalda"], "Saturation": np.nan}
    assert modelo.evaluar(d).nivel_reglas == 5


def test_valor_de_la_informacion_sugiere_medir_algo_cuando_ayuda(modelo, ejemplos):
    d = {**ejemplos["Dificultad respiratoria (sat 80 %)"], "Saturation": np.nan, "RR": np.nan}
    r = modelo.evaluar(d)
    assert {v["variable"] for v in r.voi} == {"Saturation", "RR"} and all(v["ganancia"] >= 0 for v in r.voi)
    assert r.voi == sorted(r.voi, key=lambda v: -v["ganancia"])


def test_paciente_completo_no_tiene_nada_que_medir(modelo, ejemplos):
    assert modelo.evaluar(ejemplos["Cefalea leve"]).voi == []


# --- rendimiento RNF01 -----------------------------------------------------------
def test_tiempo_de_prediccion_menor_a_3_segundos(modelo, ejemplos):
    modelo.evaluar(ejemplos["Cefalea leve"])
    tiempos = []
    for d in list(ejemplos.values()) + [{**ejemplos["Cefalea leve"], "HR": np.nan, "SBP": np.nan, "Saturation": np.nan}]:
        t0 = time.perf_counter()
        modelo.evaluar(d)
        tiempos.append(time.perf_counter() - t0)
    assert max(tiempos) < 3.0


# --- lote y métricas medidas -------------------------------------------------------
def test_lote_sobre_muestra_de_prueba(modelo):
    df = pd.read_csv("data/muestra_prueba.csv")
    res = modelo.evaluar_lote(df)
    real = df["KTAS_expert"].values
    graves = real <= 2
    assert len(df) == 1068
    assert (res["nivel_sistema"].values == real).mean() > 0.88       # reglas v2 (más estrictas) elevan el sobretriaje
    assert (res["nivel_sistema"].values[graves] > real[graves]).mean() <= 0.005         # sin subtriaje en graves
    assert (res["nivel_sistema"].values > real).mean() < 0.012                           # subtriaje total bajo


def test_lote_acepta_texto_libre_del_motivo(modelo, ejemplos):
    fila = {**ejemplos["Estable: dolor de espalda"], "Chief_complain": "Back pain, lower"}
    assert modelo.evaluar_lote(pd.DataFrame([fila])).loc[0, "Chief_complain"] == "dolor_musculoesqueletico"


def test_lote_sin_columnas_requeridas_da_error_claro(modelo):
    with pytest.raises(ValueError, match="Faltan columnas"):
        modelo.evaluar_lote(pd.DataFrame({"Age": [30]}))


def test_lote_y_paciente_coinciden(modelo, ejemplos):
    d = ejemplos["Fiebre alta con hipotensión"]
    lote = modelo.evaluar_lote(pd.DataFrame([d])).iloc[0]
    r = modelo.evaluar(d)
    assert int(lote["nivel_sistema"]) == r.nivel_sistema and lote["conjunto_min"] == min(r.conjunto)


# --- calibración medida (artefactos de src/calibrar.py) --------------------------------
@pytest.fixture(scope="module")
def nucleo():
    ruta = DIR_MODELOS / "metricas_nucleo.json"
    if not ruta.exists():
        pytest.skip("calibración no generada")
    return json.loads(ruta.read_text(encoding="utf-8"))


def test_cobertura_del_rango_cercana_al_95(nucleo):
    for n, m in nucleo["prueba_por_signos_vitales_faltantes"].items():
        if n.isdigit():
            assert m["cobertura"] >= 0.92, (n, m["cobertura"])


def test_sin_datos_faltantes_casi_siempre_un_solo_nivel(nucleo):
    assert nucleo["prueba_por_signos_vitales_faltantes"]["0"]["conjunto_un_solo_nivel"] > 0.85


def test_la_degradacion_con_faltantes_es_gradual_y_el_rango_crece(nucleo):
    p = nucleo["prueba_por_signos_vitales_faltantes"]
    acc = [p[str(n)]["accuracy"] for n in (0, 1, 2, 3, 6)]
    tam = [p[str(n)]["tamano_conjunto"] for n in (0, 1, 2, 3, 6)]
    assert acc == sorted(acc, reverse=True) and tam == sorted(tam)


def test_medir_lo_sugerido_ayuda_mas_que_medir_lo_otro(nucleo):
    v = nucleo["valor_informacion_2_faltantes"]
    assert v["midiendo_lo_sugerido"]["costo_real_medio"] < v["midiendo_lo_otro"]["costo_real_medio"] < v["sin_medir_nada"]["costo_real_medio"]


def test_los_costos_se_eligieron_con_validacion_no_con_prueba(nucleo):
    assert nucleo["casos_validacion"] == 1068 and "sensibilidad_costos_validacion" in nucleo


# --- trazabilidad -----------------------------------------------------------------------
def test_resultado_lleva_versiones_de_modelo_y_reglas(modelo, ejemplos):
    v = modelo.evaluar(ejemplos["Cefalea leve"]).versiones
    assert set(v) == {"modelo", "reglas", "variables", "detector"} and v["variables"] == 13


def test_modo_de_llegada_ya_no_es_variable_del_modelo(modelo):
    assert "Arrival mode" not in modelo.columnas and len(modelo.columnas) == 13


def test_versiones_se_guardan_en_la_base(modelo, ejemplos, ruta_db):
    from src import db
    pid = db.registrar_paciente("T", ejemplos["Cefalea leve"], modelo.evaluar(ejemplos["Cefalea leve"]), ruta=ruta_db)
    ev = db.pacientes_en_espera(ruta=ruta_db)[0]
    assert ev["extra"]["versiones"]["reglas"].startswith("2.")
