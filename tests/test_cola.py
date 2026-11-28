"""Pruebas de la cola dinámica y de la persistencia (reevaluación, historial, decisión humana)."""
from datetime import datetime, timedelta, timezone

import pytest

from src import db
from src.cola import estado_espera, ordenar_cola, resumen_cola

T0 = datetime(2026, 11, 18, 15, 0, tzinfo=timezone.utc)


def _p(nombre, nivel, minutos_atras):
    return {"nombre": nombre, "nivel": nivel, "llegada": T0 - timedelta(minutes=minutos_atras)}


def nombres(cola):
    return [p["nombre"] for p in cola]


# --- orden de la cola ------------------------------------------------------------
def test_ktas_1_y_2_siempre_primero():
    cola = ordenar_cola([_p("leve vencido", 4, 200), _p("grave", 2, 1), _p("crit", 1, 0)], T0)
    assert nombres(cola) == ["crit", "grave", "leve vencido"]


def test_a_igual_nivel_atiende_primero_el_que_llego_antes():
    cola = ordenar_cola([_p("B", 3, 5), _p("A", 3, 20)], T0)
    assert nombres(cola) == ["A", "B"]


def test_paciente_sube_en_la_cola_a_medida_que_consume_su_tiempo():
    nuevo_3 = _p("ktas3", 3, 0)
    ktas4 = _p("ktas4", 4, 0)
    # al llegar: el KTAS 3 (límite 30 min) ya va primero
    assert nombres(ordenar_cola([ktas4, nuevo_3], T0))[0] == "ktas3"
    # un KTAS 4 que lleva 50 min (límite en 10) pasa a un KTAS 3 que acaba de llegar (límite en 30)
    cola = ordenar_cola([_p("ktas3", 3, 0), _p("ktas4", 4, 50)], T0)
    assert nombres(cola) == ["ktas4", "ktas3"]


def test_estados_de_espera():
    assert estado_espera(3, 10) == "en tiempo"
    assert estado_espera(3, 23) == "por vencer"      # >= 75 % de 30
    assert estado_espera(3, 30) == "vencido"
    assert estado_espera(1, 0) == "inmediato"


def test_resumen_y_posiciones():
    cola = ordenar_cola([_p("a", 1, 0), _p("b", 3, 40), _p("c", 4, 10)], T0)
    assert [p["posicion"] for p in cola] == [1, 2, 3]
    r = resumen_cola(cola)
    assert r["total"] == 3 and r["criticos"] == 1 and r["vencidos"] == 1


# --- persistencia y reevaluación -------------------------------------------------
def test_registro_y_lectura(modelo, ejemplos, ruta_db):
    d = ejemplos["Estable: dolor de espalda"]
    pid = db.registrar_paciente("Paciente X", d, modelo.evaluar(d), llegada=T0, ruta=ruta_db)
    en_espera = db.pacientes_en_espera(ruta_db)
    assert len(en_espera) == 1 and en_espera[0]["id"] == pid and en_espera[0]["nivel"] >= 4


def test_cola_se_reordena_al_reevaluar_un_paciente(modelo, ejemplos, ruta_db):
    leve, grave = ejemplos["Estable: dolor de espalda"], ejemplos["Fiebre alta con hipotensión"]
    id_a = db.registrar_paciente("A (estable)", leve, modelo.evaluar(leve), llegada=T0, ruta=ruta_db)
    id_b = db.registrar_paciente("B (grave)", grave, modelo.evaluar(grave), llegada=T0 + timedelta(minutes=1), ruta=ruta_db)
    antes = nombres(ordenar_cola(db.pacientes_en_espera(ruta_db), T0 + timedelta(minutes=2)))
    assert antes == ["B (grave)", "A (estable)"]

    # A se deteriora: saturación 82 % y FC 135
    peor = {**leve, "Saturation": 82, "HR": 135, "RR": 26}
    info = db.reevaluar(id_a, peor, modelo.evaluar(peor), fecha=T0 + timedelta(minutes=2), ruta=ruta_db)
    assert info["deterioro"] and info["nivel_final"] <= 2 and info["nivel_final"] < info["nivel_previo"]

    despues = ordenar_cola(db.pacientes_en_espera(ruta_db), T0 + timedelta(minutes=3))
    # A llegó antes que B y ahora es KTAS 2: pasa al primer lugar
    assert nombres(despues)[0] == "A (estable)"
    assert nombres(despues) != antes
    assert len(db.historial(id_a, ruta_db)) == 2


def test_mejoria_no_marca_deterioro(modelo, ejemplos, ruta_db):
    grave, estable = ejemplos["Dificultad respiratoria (sat 80 %)"], ejemplos["Estable: dolor de espalda"]
    pid = db.registrar_paciente("P", grave, modelo.evaluar(grave), llegada=T0, ruta=ruta_db)
    info = db.reevaluar(pid, {**grave, "Saturation": 98, "HR": 80, "RR": 16}, modelo.evaluar({**grave, "Saturation": 98, "HR": 80, "RR": 16}), ruta=ruta_db)
    assert not info["deterioro"]


def test_marcar_atendido_lo_saca_de_la_cola(modelo, ejemplos, ruta_db):
    d = ejemplos["Estable: dolor de espalda"]
    pid = db.registrar_paciente("P", d, modelo.evaluar(d), ruta=ruta_db)
    db.marcar_atendido(pid, ruta=ruta_db)
    assert db.pacientes_en_espera(ruta_db) == [] and db.contar_atendidos(ruta_db) == 1


# --- decisión del personal -------------------------------------------------------
def test_cambiar_nivel_exige_motivo(modelo, ejemplos, ruta_db):
    d = ejemplos["Estable: dolor de espalda"]
    r = modelo.evaluar(d)
    with pytest.raises(ValueError, match="motivo"):
        db.registrar_paciente("P", d, r, nivel_manual=2, motivo_manual="", ruta=ruta_db)


def test_cambio_manual_queda_registrado_y_gobierna_el_nivel(modelo, ejemplos, ruta_db):
    d = ejemplos["Estable: dolor de espalda"]
    r = modelo.evaluar(d)
    db.registrar_paciente("P", d, r, nivel_manual=3, motivo_manual="Antecedente de cardiopatía", ruta=ruta_db)
    p = db.pacientes_en_espera(ruta_db)[0]
    assert p["nivel"] == 3 and p["nivel_manual"] == 3 and "cardiopatía" in p["motivo_manual"]
    assert p["nivel_modelo"] == r.nivel_modelo  # lo que dijo la IA no se pierde


def test_confirmar_el_nivel_sugerido_no_exige_motivo(modelo, ejemplos, ruta_db):
    d = ejemplos["Cefalea leve"]
    r = modelo.evaluar(d)
    db.registrar_paciente("P", d, r, nivel_manual=r.nivel_sistema, ruta=ruta_db)
    assert db.pacientes_en_espera(ruta_db)[0]["motivo_manual"] == "Confirmado por el personal"


def test_nombre_vacio_genera_codigo_automatico(modelo, ejemplos, ruta_db):
    d = ejemplos["Estable: dolor de espalda"]
    p1 = db.registrar_paciente("  ", d, modelo.evaluar(d), ruta=ruta_db)
    p2 = db.registrar_paciente(None, d, modelo.evaluar(d), ruta=ruta_db)
    p3 = db.registrar_paciente("Ana Ficticia", d, modelo.evaluar(d), ruta=ruta_db)
    nombres = {p["id"]: p["nombre"] for p in db.pacientes_en_espera(ruta=ruta_db)}
    assert nombres[p1] == db.codigo_paciente(p1) and nombres[p2] == db.codigo_paciente(p2)
    assert nombres[p1] != nombres[p2] and nombres[p1].startswith("P-")
    assert nombres[p3] == "Ana Ficticia"                              # si se escribe un nombre, se respeta


def test_cola_de_demostracion_solo_si_la_base_esta_vacia(modelo, ruta_db, monkeypatch):
    from src.demo import sembrar_si_vacia
    monkeypatch.setenv("TRIAJE_DEMO_AUTO", "1")
    assert sembrar_si_vacia(modelo, ruta=ruta_db) == 7
    assert sembrar_si_vacia(modelo, ruta=ruta_db) == 0                # ya hay pacientes: no se vuelve a sembrar
    db.vaciar(ruta=ruta_db)
    monkeypatch.setenv("TRIAJE_DEMO_AUTO", "0")
    assert sembrar_si_vacia(modelo, ruta=ruta_db) == 0                # desactivada por variable de entorno
