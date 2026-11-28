"""Persistencia: pacientes y su historial de evaluaciones.

Dos modos, con la MISMA interfaz para el resto del sistema:

* **Supabase (PostgreSQL)**: si hay credenciales (variable de entorno ``DATABASE_URL`` o los
  secretos de Streamlit, ver ``.streamlit/secrets.toml.example``). Los datos persisten.
* **SQLite local**: si no hay credenciales, o si la conexión a Supabase falla (la app sigue
  funcionando y avisa). Los datos se pierden al reiniciar la nube.

Orden de decisión: ruta explícita (pruebas) → variable ``TRIAJE_DB`` → Supabase → SQLite.

Cada reevaluación agrega una fila en ``evaluaciones``; el nivel vigente de un paciente es el de
su última evaluación. Así queda la trazabilidad de qué decidió el sistema, qué decidió el
personal y por qué.
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import math

import numpy as np

from .modelo import Resultado

RAIZ = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------------
# Esquema (SQLite y PostgreSQL). Fechas y listas se guardan como texto (ISO 8601 / JSON).
# --------------------------------------------------------------------------------------------
_COLUMNAS_EVALUACIONES = """
    paciente_id {tipo_id} NOT NULL REFERENCES pacientes(id),
    fecha TEXT NOT NULL,
    datos TEXT NOT NULL,
    nivel_modelo INTEGER NOT NULL,
    confianza {tipo_real} NOT NULL,
    nivel_reglas INTEGER NOT NULL,
    motivos TEXT NOT NULL,
    nivel_sistema INTEGER NOT NULL,
    revision_humana INTEGER NOT NULL,
    nivel_manual INTEGER,
    motivo_manual TEXT,
    nivel_final INTEGER NOT NULL,
    deterioro INTEGER NOT NULL DEFAULT 0,
    extra TEXT
"""

ESQUEMA_SQLITE = f"""
CREATE TABLE IF NOT EXISTS pacientes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre TEXT NOT NULL,
    llegada TEXT NOT NULL,
    estado TEXT NOT NULL DEFAULT 'en_espera',
    atendido_en TEXT
);
CREATE TABLE IF NOT EXISTS evaluaciones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    {_COLUMNAS_EVALUACIONES.format(tipo_id="INTEGER", tipo_real="REAL")}
);
"""

ESQUEMA_POSTGRES = [
    """CREATE TABLE IF NOT EXISTS pacientes (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        nombre TEXT NOT NULL,
        llegada TEXT NOT NULL,
        estado TEXT NOT NULL DEFAULT 'en_espera',
        atendido_en TEXT
    )""",
    f"""CREATE TABLE IF NOT EXISTS evaluaciones (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        {_COLUMNAS_EVALUACIONES.format(tipo_id="BIGINT", tipo_real="DOUBLE PRECISION")}
    )""",
    # Seguridad: Supabase expone por API pública las tablas del esquema `public`. Activar RLS sin
    # políticas las deja cerradas a esa API. La app se conecta por SQL directo con el rol `postgres`,
    # que no se ve afectado.
    "ALTER TABLE evaluaciones ADD COLUMN IF NOT EXISTS extra TEXT",      # migración de bases creadas antes
    "ALTER TABLE pacientes ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE evaluaciones ENABLE ROW LEVEL SECURITY",
]

# --------------------------------------------------------------------------------------------
# Estado de la conexión
# --------------------------------------------------------------------------------------------
_lock = threading.Lock()
_pools: dict[str, object] = {}
_esquemas_listos: set[str] = set()
_falla_hasta = 0.0           # tras un fallo, no se reintenta Supabase hasta este instante
ultimo_error: str | None = None
REINTENTO_SEGUNDOS = 60


def ruta_por_defecto() -> Path:
    env = os.environ.get("TRIAJE_DB")
    if env:
        return Path(env)
    destino = RAIZ / "data" / "triaje.db"
    try:
        destino.parent.mkdir(exist_ok=True)
        with open(destino.parent / ".escritura", "w"):
            pass
        return destino
    except OSError:  # disco de solo lectura (algunos hostings)
        return Path(tempfile.gettempdir()) / "triaje.db"


def ahora_utc() -> datetime:
    return datetime.now(timezone.utc)


def _config_postgres() -> str | None:
    """Cadena de conexión a PostgreSQL si hay credenciales; si no, None.

    Acepta (en este orden): variable de entorno DATABASE_URL; secreto DATABASE_URL de Streamlit;
    o la sección [supabase] de los secretos (host, port, user, password, dbname), que evita tener
    que codificar caracteres especiales de la contraseña.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        return url
    try:
        import streamlit as st

        secretos = st.secrets
        if "DATABASE_URL" in secretos and str(secretos["DATABASE_URL"]).strip():
            return str(secretos["DATABASE_URL"]).strip()
        if "supabase" in secretos:
            from psycopg.conninfo import make_conninfo

            s = dict(secretos["supabase"])
            return make_conninfo(
                host=s["host"], port=int(s.get("port", 5432)), user=s["user"], password=s["password"],
                dbname=s.get("dbname", "postgres"), sslmode=s.get("sslmode", "require"),
            )
    except Exception:  # sin secretos configurados (o sin Streamlit): modo SQLite
        return None
    return None


def _obtener_pool(conninfo: str):
    with _lock:
        if conninfo in _pools:
            return _pools[conninfo]
        import psycopg
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        # Prueba directa primero: falla rápido y con el mensaje real (credenciales, red, proyecto pausado)
        psycopg.connect(conninfo, connect_timeout=10).close()
        pool = ConnectionPool(
            conninfo, min_size=1, max_size=4, open=False, timeout=15,
            # prepare_threshold=None: compatible con el "Transaction pooler" de Supabase (puerto 6543)
            kwargs={"row_factory": dict_row, "prepare_threshold": None, "connect_timeout": 10},
            check=ConnectionPool.check_connection,   # descarta conexiones que el servidor cerró
        )
        pool.open(wait=True, timeout=15)
        _pools[conninfo] = pool
        return pool


class _Conexion:
    """Envoltorio mínimo: el resto del código escribe SQL con '?' y funciona en ambos motores."""

    def __init__(self, raw, postgres: bool):
        self.raw, self.postgres = raw, postgres

    def execute(self, sql: str, params=()):
        if self.postgres:
            sql = sql.replace("?", "%s")
        return self.raw.execute(sql, params)


def _asegurar_esquema_postgres(raw, conninfo: str) -> None:
    with _lock:
        if conninfo in _esquemas_listos:
            return
        for sentencia in ESQUEMA_POSTGRES:
            raw.execute(sentencia)
        raw.commit()
        _esquemas_listos.add(conninfo)


@contextmanager
def conexion(ruta: Path | None = None):
    global _falla_hasta, ultimo_error
    conninfo = None
    if ruta is None and not os.environ.get("TRIAJE_DB") and time.time() >= _falla_hasta:
        conninfo = _config_postgres()

    if conninfo:
        try:
            pool = _obtener_pool(conninfo)
            cm = pool.connection()
            raw = cm.__enter__()
            _asegurar_esquema_postgres(raw, conninfo)
            ultimo_error = None
        except Exception as e:  # sin red, credenciales incorrectas, proyecto pausado...
            _falla_hasta = time.time() + REINTENTO_SEGUNDOS
            ultimo_error = f"{type(e).__name__}: {str(e).strip()[:240]}"
            _pools.pop(conninfo, None)
            conninfo = None
        else:
            try:
                yield _Conexion(raw, True)
            except BaseException as e:
                if not cm.__exit__(type(e), e, e.__traceback__):
                    raise
            else:
                cm.__exit__(None, None, None)   # confirma la transacción
            return

    destino = Path(ruta) if ruta else ruta_por_defecto()
    con = sqlite3.connect(destino)
    con.row_factory = sqlite3.Row
    con.executescript(ESQUEMA_SQLITE)
    if "extra" not in [c[1] for c in con.execute("PRAGMA table_info(evaluaciones)").fetchall()]:
        con.execute("ALTER TABLE evaluaciones ADD COLUMN extra TEXT")      # migración de bases creadas antes
    try:
        yield _Conexion(con, False)
        con.commit()
    finally:
        con.close()


def estado() -> dict:
    """Qué base de datos se está usando realmente (para mostrarlo en la app)."""
    with conexion() as con:
        con.execute("SELECT 1").fetchone()
        usa_pg = con.postgres
    quiso_pg = _config_postgres() is not None and not os.environ.get("TRIAJE_DB")
    return {
        "motor": "Supabase (PostgreSQL)" if usa_pg else "SQLite local",
        "persistente": usa_pg,
        "configurado_supabase": quiso_pg,
        "error": ultimo_error if (quiso_pg and not usa_pg) else None,
    }


# --------------------------------------------------------------------------------------------
# Operaciones (misma interfaz de siempre)
# --------------------------------------------------------------------------------------------
def _sin_nan(datos: dict) -> dict:
    """NaN/None (dato no medido) se guarda como null."""
    return {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else v) for k, v in datos.items()}


def _con_nan(datos: dict) -> dict:
    return {k: (np.nan if v is None else v) for k, v in datos.items()}


def _guardar_evaluacion(con, paciente_id: int, datos: dict, r: Resultado, fecha: datetime,
                        nivel_manual: int | None, motivo_manual: str | None, extra: dict | None = None) -> dict:
    """Autonomía asimétrica: el sistema puede SUBIR el nivel de un paciente (queda como propuesta provisional hasta
    que el personal la acepte o rechace) pero nunca lo baja solo: si el nuevo cálculo es menos grave, el nivel
    vigente se mantiene y la bajada queda como sugerencia."""
    if nivel_manual is not None:
        if nivel_manual not in (1, 2, 3, 4, 5):
            raise ValueError("El nivel manual debe estar entre 1 y 5.")
        if nivel_manual == r.nivel_sistema:
            motivo_manual = (motivo_manual or "").strip() or "Confirmado por el personal"
        elif not (motivo_manual and len(motivo_manual.strip()) >= 5):
            raise ValueError("Para cambiar el nivel sugerido debe escribir un motivo (mín. 5 caracteres).")
    previa = con.execute(
        "SELECT nivel_final FROM evaluaciones WHERE paciente_id=? ORDER BY id DESC LIMIT 1", (paciente_id,)
    ).fetchone()
    nivel_previo = previa["nivel_final"] if previa else None
    ex = {"probabilidades": [round(float(x), 4) for x in r.probabilidades], "conjunto": list(r.conjunto),
          "faltantes": list(r.faltantes), "voi": list(r.voi), "versiones": dict(getattr(r, "versiones", {}) or {}),
          "atipico": getattr(r, "atipico", None)}
    ex.update(extra or {})
    if nivel_manual is not None:
        nivel_final = nivel_manual
    elif nivel_previo is None:
        nivel_final = r.nivel_sistema
    elif r.nivel_sistema < nivel_previo:
        nivel_final = r.nivel_sistema; ex["propuesta"] = {"nivel": r.nivel_sistema, "desde": nivel_previo, "estado": "pendiente"}
    elif r.nivel_sistema > nivel_previo:
        nivel_final = nivel_previo; ex["sugiere_bajar"] = int(r.nivel_sistema)
    else:
        nivel_final = nivel_previo
    deterioro = int(nivel_previo is not None and nivel_final < nivel_previo)
    con.execute(
        """INSERT INTO evaluaciones (paciente_id, fecha, datos, nivel_modelo, confianza, nivel_reglas, motivos,
           nivel_sistema, revision_humana, nivel_manual, motivo_manual, nivel_final, deterioro, extra)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (paciente_id, fecha.isoformat(), json.dumps(_sin_nan(datos)), int(r.nivel_modelo), float(r.confianza), int(r.nivel_reglas),
         json.dumps(r.motivos_reglas, ensure_ascii=False), int(r.nivel_sistema), int(r.revision_humana),
         nivel_manual, (motivo_manual or "").strip() or None, int(nivel_final), deterioro,
         json.dumps(ex, ensure_ascii=False)),
    )
    return {"nivel_final": nivel_final, "nivel_previo": nivel_previo, "deterioro": bool(deterioro),
            "propuesta": ex.get("propuesta"), "sugiere_bajar": ex.get("sugiere_bajar")}


def codigo_paciente(pid: int) -> str:
    """Código automático del paciente a partir de su id."""
    return f"P-{pid:04d}"


def registrar_paciente(nombre: str | None, datos: dict, r: Resultado, *, nivel_manual: int | None = None,
                       motivo_manual: str | None = None, llegada: datetime | None = None,
                       ruta: Path | None = None, extra: dict | None = None) -> int:
    llegada = llegada or ahora_utc()
    nombre = (nombre or "").strip()
    with conexion(ruta) as con:
        fila = con.execute("INSERT INTO pacientes (nombre, llegada) VALUES (?,?) RETURNING id",
                           (nombre, llegada.isoformat())).fetchone()
        pid = int(fila["id"])
        if not nombre:                                   # sin nombre: se asigna un código automático P-0001, P-0002…
            con.execute("UPDATE pacientes SET nombre=? WHERE id=?", (codigo_paciente(pid), pid))
        _guardar_evaluacion(con, pid, datos, r, llegada, nivel_manual, motivo_manual, extra)
    return pid


def reevaluar(paciente_id: int, datos: dict, r: Resultado, *, nivel_manual: int | None = None,
              motivo_manual: str | None = None, fecha: datetime | None = None, ruta: Path | None = None,
              extra: dict | None = None) -> dict:
    with conexion(ruta) as con:
        return _guardar_evaluacion(con, paciente_id, datos, r, fecha or ahora_utc(), nivel_manual, motivo_manual, extra)


def resolver_propuesta(paciente_id: int, aceptar: bool, ruta: Path | None = None) -> dict:
    """El personal acepta o rechaza lo que propuso el sistema (subir provisionalmente, o bajar).
    Aceptar una subida confirma el nivel; rechazarla restituye el nivel previo. Aceptar una bajada la aplica."""
    with conexion(ruta) as con:
        f = con.execute("SELECT * FROM evaluaciones WHERE paciente_id=? ORDER BY id DESC LIMIT 1", (paciente_id,)).fetchone()
        ex = json.loads(f["extra"] or "{}")
        eid = f["id"]
        if "propuesta" in ex and ex["propuesta"]["estado"] == "pendiente":
            ex["propuesta"]["estado"] = "aceptada" if aceptar else "rechazada"
            nuevo = f["nivel_final"] if aceptar else ex["propuesta"]["desde"]
            con.execute("UPDATE evaluaciones SET extra=?, nivel_final=?, deterioro=? WHERE id=?",
                        (json.dumps(ex, ensure_ascii=False), int(nuevo), int(aceptar), eid))
            return {"nivel_final": int(nuevo), "accion": ex["propuesta"]["estado"]}
        if "sugiere_bajar" in ex:
            nuevo = int(ex.pop("sugiere_bajar")) if aceptar else f["nivel_final"]
            ex["bajada"] = "aceptada" if aceptar else "rechazada"
            con.execute("UPDATE evaluaciones SET extra=?, nivel_final=? WHERE id=?",
                        (json.dumps(ex, ensure_ascii=False), int(nuevo), eid))
            return {"nivel_final": int(nuevo), "accion": ex["bajada"]}
    return {"nivel_final": None, "accion": "nada_pendiente"}


def _fila_a_paciente(f) -> dict:
    return {
        "id": f["id"], "nombre": f["nombre"], "llegada": datetime.fromisoformat(f["llegada"]),
        "nivel": f["nivel_final"], "nivel_modelo": f["nivel_modelo"], "confianza": f["confianza"],
        "nivel_reglas": f["nivel_reglas"], "motivos": json.loads(f["motivos"]),
        "revision_humana": bool(f["revision_humana"]), "nivel_manual": f["nivel_manual"],
        "motivo_manual": f["motivo_manual"], "deterioro": bool(f["deterioro"]),
        "datos": _con_nan(json.loads(f["datos"])), "ultima_evaluacion": datetime.fromisoformat(f["fecha"]),
        "extra": (ex := json.loads(f["extra"] or "{}")), "probabilidades": ex.get("probabilidades"),
        "conjunto": ex.get("conjunto", []), "faltantes": ex.get("faltantes", []),
        "propuesta_pendiente": (ex["propuesta"]["nivel"] if ex.get("propuesta", {}).get("estado") == "pendiente" else None),
        "sugiere_bajar": ex.get("sugiere_bajar"),
    }


def pacientes_en_espera(ruta: Path | None = None) -> list[dict]:
    """Pacientes en espera con los datos de su evaluación más reciente."""
    with conexion(ruta) as con:
        filas = con.execute(
            """SELECT p.id, p.nombre, p.llegada, e.* FROM pacientes p
               JOIN evaluaciones e ON e.id = (SELECT MAX(id) FROM evaluaciones WHERE paciente_id = p.id)
               WHERE p.estado = 'en_espera'"""
        ).fetchall()
    # `e.*` pisa id con el id de la evaluación; recuperamos el del paciente
    res = []
    for f in filas:
        d = _fila_a_paciente(f)
        d["id"] = f["paciente_id"]
        res.append(d)
    return res


def historial(paciente_id: int, ruta: Path | None = None) -> list[dict]:
    with conexion(ruta) as con:
        filas = con.execute("SELECT * FROM evaluaciones WHERE paciente_id=? ORDER BY id", (paciente_id,)).fetchall()
    return [dict(f) | {"motivos": json.loads(f["motivos"]), "datos": _con_nan(json.loads(f["datos"])), "extra": json.loads(f["extra"] or "{}")} for f in filas]


def marcar_atendido(paciente_id: int, cuando: datetime | None = None, ruta: Path | None = None) -> None:
    with conexion(ruta) as con:
        con.execute("UPDATE pacientes SET estado='atendido', atendido_en=? WHERE id=?",
                    ((cuando or ahora_utc()).isoformat(), paciente_id))


def contar_atendidos(ruta: Path | None = None) -> int:
    with conexion(ruta) as con:
        fila = con.execute("SELECT COUNT(*) AS n FROM pacientes WHERE estado='atendido'").fetchone()
        return int(fila["n"])


def vaciar(ruta: Path | None = None) -> None:
    with conexion(ruta) as con:
        con.execute("DELETE FROM evaluaciones")
        con.execute("DELETE FROM pacientes")
