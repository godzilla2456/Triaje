"""Pruebas del modo PostgreSQL/Supabase.

* La prueba de respaldo (fallback) corre siempre.
* Las pruebas contra un PostgreSQL real solo corren si defines TEST_DATABASE_URL, por ejemplo:
    TEST_DATABASE_URL=postgresql://postgres:clave@localhost:5432/postgres python -m pytest tests/test_db_supabase.py
  ATENCIÓN: esas pruebas VACÍAN las tablas pacientes y evaluaciones de esa base. Usa una base de pruebas.
"""
import os
from datetime import timedelta

import pytest

from src import db
from src.cola import ordenar_cola

URL_PRUEBA = os.environ.get("TEST_DATABASE_URL")
requiere_pg = pytest.mark.skipif(not URL_PRUEBA, reason="define TEST_DATABASE_URL para probar PostgreSQL")


@pytest.fixture()
def sin_supabase(monkeypatch, tmp_path):
    monkeypatch.delenv("TRIAJE_DB", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(db, "ruta_por_defecto", lambda: tmp_path / "respaldo.db")
    monkeypatch.setattr(db, "_falla_hasta", 0.0)
    monkeypatch.setattr(db, "ultimo_error", None)
    return monkeypatch


def test_si_supabase_no_responde_la_app_sigue_con_sqlite(sin_supabase, modelo, ejemplos):
    sin_supabase.setenv("DATABASE_URL", "postgresql://postgres:x@127.0.0.1:1/postgres")  # nadie escucha ahí
    e = db.estado()
    assert e["motor"] == "SQLite local" and not e["persistente"]
    assert e["configurado_supabase"] and e["error"]            # avisa en vez de caerse
    d = ejemplos["Estable: dolor de espalda"]
    pid = db.registrar_paciente("RESPALDO", d, modelo.evaluar(d))
    assert [p["nombre"] for p in db.pacientes_en_espera()] == ["RESPALDO"] and pid == 1


def test_sin_credenciales_usa_sqlite(sin_supabase):
    e = db.estado()
    assert e["motor"] == "SQLite local" and not e["configurado_supabase"] and e["error"] is None


@pytest.fixture()
def pg(monkeypatch):
    monkeypatch.delenv("TRIAJE_DB", raising=False)
    monkeypatch.setenv("DATABASE_URL", URL_PRUEBA)
    monkeypatch.setattr(db, "_falla_hasta", 0.0)
    assert db.estado()["motor"] == "Supabase (PostgreSQL)", db.ultimo_error
    db.vaciar()
    yield
    db.vaciar()


@requiere_pg
def test_pg_flujo_completo_registro_reevaluacion_y_cola(pg, modelo, ejemplos):
    ahora = db.ahora_utc()
    a, b = ejemplos["Estable: dolor de espalda"], ejemplos["Cefalea leve"]
    pa = db.registrar_paciente("A", a, modelo.evaluar(a), llegada=ahora - timedelta(minutes=10))
    db.registrar_paciente("B", b, modelo.evaluar(b), llegada=ahora - timedelta(minutes=5))
    antes = [p["nombre"] for p in ordenar_cola(db.pacientes_en_espera(), ahora)]

    grave = dict(a, Saturation=82, RR=28, HR=118)
    info = db.reevaluar(pa, grave, modelo.evaluar(grave))
    despues = [p["nombre"] for p in ordenar_cola(db.pacientes_en_espera(), ahora)]

    assert info["deterioro"] and antes != despues and despues[0] == "A"
    assert len(db.historial(pa)) == 2
    db.marcar_atendido(pa)
    assert db.contar_atendidos() == 1 and [p["nombre"] for p in db.pacientes_en_espera()] == ["B"]


@requiere_pg
def test_pg_persiste_entre_conexiones_y_tiene_rls(pg, modelo, ejemplos):
    d = ejemplos["Estable: dolor de espalda"]
    db.registrar_paciente("PERSISTE", d, modelo.evaluar(d))
    db._pools.clear()                                    # simula un reinicio de la app
    assert [p["nombre"] for p in db.pacientes_en_espera()] == ["PERSISTE"]
    with db.conexion() as con:
        filas = con.execute("SELECT relname, relrowsecurity FROM pg_class WHERE relname IN ('pacientes','evaluaciones')").fetchall()
    assert len(filas) == 2 and all(f["relrowsecurity"] for f in filas)   # API pública cerrada (RLS activo)


@requiere_pg
def test_pg_exige_motivo_al_cambiar_el_nivel(pg, modelo, ejemplos):
    d = ejemplos["Estable: dolor de espalda"]
    r = modelo.evaluar(d)
    otro = 1 if r.nivel_sistema != 1 else 2
    with pytest.raises(ValueError):
        db.registrar_paciente("X", d, r, nivel_manual=otro, motivo_manual="")
    assert db.pacientes_en_espera() == []                # no quedó nada a medias
