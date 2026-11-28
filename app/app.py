"""Sistema inteligente de apoyo al triaje — app web (Streamlit).

Ejecutar:  streamlit run app/app.py
"""
from __future__ import annotations

import io
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import db, vigia
from src.agente import AgenteTriaje, RedactorLLM
from src.cola import NOMBRE_NIVEL, TIEMPO_OBJETIVO_MIN, ordenar_cola, resumen_cola
from src.demo import EJEMPLOS, cargar_cola_demo, sembrar_si_vacia
from src.explicabilidad import (ETIQUETA_MOTIVO, MENTAL, SEXO, Explicador, texto_explicacion)
from src.modelo import DIR_MODELOS, ModeloTriaje
from src.preprocesamiento import NOMBRES_VARIABLES, validar_signos

TZ = ZoneInfo("America/Lima")
COLOR = {1: "#C62828", 2: "#E65100", 3: "#F9A825", 4: "#2E7D32", 5: "#1565C0"}
TEXTO_SOBRE = {1: "#fff", 2: "#fff", 3: "#1a1a1a", 4: "#fff", 5: "#fff"}

st.set_page_config(page_title="Triaje · Urgencias", layout="wide")
# Vista de producción (por defecto): solo lo que necesita el personal. La vista técnica (paneles de IA, métricas, demostración)
# es opcional y no aparece en ningún menú: se abre agregando «?modo=tecnico» a la dirección de la app.
TECNICO = st.query_params.get("modo") == "tecnico"

st.markdown(
    """
<style>
.nivel-badge {border-radius: 12px; padding: 14px 18px; display:block; margin-bottom: 6px;}
.nivel-badge .n {font-size: 2rem; font-weight: 800; line-height: 1.1;}
.nivel-badge .s {font-size: .95rem; opacity:.95;}
.pos {border-radius: 50%; width: 38px; height: 38px; display:inline-flex; align-items:center;
      justify-content:center; font-weight:800; font-size:1.05rem;}
.chip {display:inline-block; padding: 1px 9px; border-radius: 10px; font-size:.78rem; margin-right:4px; font-weight:600;}
.chip-rojo {background:#FDECEA; color:#B71C1C;} .chip-amar {background:#FFF4D6; color:#8A5A00;}
.chip-azul {background:#E3F0FF; color:#0D47A1;} .chip-verde {background:#E6F4EA; color:#1B5E20;}
.rango {font-size:.95rem; opacity:.85; margin:-2px 0 8px 2px;}
.alerta-fila {border-left:4px solid #E65100; background:#FFF4E5; padding:6px 12px; border-radius:6px; margin-bottom:6px; font-size:.92rem; color:#4a2a00;}
div[data-testid="stMetricValue"] {font-size: 1.7rem;}
</style>
""",
    unsafe_allow_html=True,
)



# ----------------------------------------------------------------------------- recursos
@st.cache_resource(show_spinner="Cargando modelo…")
def cargar_modelo() -> ModeloTriaje:
    return ModeloTriaje()


@st.cache_resource(show_spinner=False)
def cargar_explicador() -> Explicador:
    return Explicador(cargar_modelo().rf)


def clave_llm() -> str | None:
    """Clave de IA generativa (opcional) en los secretos de Streamlit: [anthropic] api_key = "..."."""
    try:
        return st.secrets["anthropic"]["api_key"] or None
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def cargar_sugeridor():
    """Opcional: solo si `sentence-transformers` está instalado. Sin él, el sistema funciona igual."""
    try:
        from src.encoder_motivo import SugeridorMotivo
        s = SugeridorMotivo()
        return s if s.disponible else None
    except Exception:
        return None


def crear_agente() -> AgenteTriaje:
    redactor = None
    if clave_llm() and st.session_state.get("usar_llm"):
        try:
            redactor = RedactorLLM(clave_llm(), modelo=st.secrets["anthropic"].get("modelo", "claude-sonnet-5-5"))
        except Exception:
            redactor = None
    return AgenteTriaje(modelo, cargar_explicador() if TECNICO else None, redactor, sugeridor=cargar_sugeridor())


modelo = cargar_modelo()
CATEGORIAS = sorted([c for c in modelo.mapa.values() if c in ETIQUETA_MOTIVO], key=lambda c: ETIQUETA_MOTIVO[c])


def hora_local(dt: datetime) -> str:
    return dt.astimezone(TZ).strftime("%H:%M")


def fmt(v, f="{:.0f}") -> str:
    return "—" if v is None or pd.isna(v) else f.format(v)


def badge_nivel(nivel: int, rango: str = "") -> str:
    obj = TIEMPO_OBJETIVO_MIN[nivel]
    meta = "sin espera" if obj == 0 else f"atención en ≤ {obj} min"
    return (f'<span class="nivel-badge" style="background:{COLOR[nivel]};color:{TEXTO_SOBRE[nivel]}">'
            f'<span class="n">KTAS {nivel}</span><br><span class="s">{NOMBRE_NIVEL[nivel]} · {meta}</span></span>')


def rango_texto(conjunto: list[int]) -> str:
    return f"KTAS {min(conjunto)}–{max(conjunto)}" if len(conjunto) > 1 else ""


# ----------------------------------------------------------------------------- franja de atención (≤ 2 avisos)
def franja_atencion():
    """Como máximo dos avisos de la cola, los más importantes; cada uno se repite como mucho cada 10 min."""
    ss = st.session_state
    ahora = db.ahora_utc()
    t = ss.get("alertas_t")
    if t is None or (ahora - t).total_seconds() > 45:
        try:
            cola = ordenar_cola(db.pacientes_en_espera(), ahora)
            ss["alertas"] = vigia.alertas(cola, ahora, ss.setdefault("alertas_vistas", {}))
        except Exception:
            ss["alertas"] = []
        ss["alertas_t"] = ahora
    for a in ss.get("alertas", []):
        st.markdown(f'<div class="alerta-fila">{a["texto"]}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- pantalla 1: ingreso
def aplicar_ejemplo():
    d = EJEMPLOS.get(st.session_state.get("ejemplo"))
    if d:
        st.session_state.update({
            "f_sexo": d["Sex"], "f_edad": d["Age"], "f_trauma": d["Injury"],
            "f_motivo": d["Chief_complain"], "f_mental": d["Mental"], "f_dolor": d["Pain"], "f_nrs": int(d["NRS_pain"]),
            "f_sbp": int(d["SBP"]), "f_dbp": int(d["DBP"]), "f_hr": int(d["HR"]), "f_rr": int(d["RR"]),
            "f_bt": float(d["BT"]), "f_sat": int(d["Saturation"]),
        })


def _nan(v):
    return np.nan if v is None else v


def datos_formulario() -> dict:
    ss = st.session_state
    return {"Sex": ss.f_sexo, "Age": ss.f_edad, "Injury": ss.f_trauma,
            "Chief_complain": ss.f_motivo, "Mental": ss.f_mental, "Pain": ss.f_dolor,
            "NRS_pain": ss.f_nrs if ss.f_dolor == 1 else 0, "SBP": _nan(ss.f_sbp), "DBP": _nan(ss.f_dbp),
            "HR": _nan(ss.f_hr), "RR": _nan(ss.f_rr), "BT": _nan(ss.f_bt), "Saturation": _nan(ss.f_sat)}


def panel_razonamiento(inf):
    """Solo vista técnica: qué hizo el agente y con qué probabilidades."""
    res = inf.resultado
    with st.expander("Razonamiento del sistema (vista técnica)", expanded=True):
        c1, c2 = st.columns(2)
        c1.caption("P(nivel real | datos observados), tras modelo y reglas")
        c1.bar_chart(pd.Series(res.probabilidades, index=[f"KTAS {n}" for n in range(1, 6)]), height=170)
        c2.write(f"**Estimador:** {modelo.cal.get('estimador', 'rf')} · **Costos (subtriaje por nivel real):** "
                 + ", ".join(f"{k}:{v:g}" for k, v in modelo.cal.get("peso_subtriaje", {}).items()))
        c2.write("**Versiones:** " + ", ".join(f"{k} {v}" for k, v in res.versiones.items()))
        c2.write(f"**Plausibles (95 %):** {res.conjunto} · **Faltan:** {res.faltantes or 'ninguno'} · **{res.ms:.0f} ms**")
        if res.atipico is not None:
            c2.write("**Caso atípico (no supervisado):** " + (f"sí, por {', '.join(res.atipico['variables']) or 'la combinación de datos'}; el modelo extrapola y sus probabilidades son menos confiables. No cambia el nivel."
                                                              if res.atipico["atipico"] else "no (dentro de lo habitual en los datos de entrenamiento)")
                     + f" · puntuación {res.atipico['puntuacion']} (umbral {res.atipico['umbral']})")
        c2.write("**Valor de la información:** " + (", ".join(f"{NOMBRES_VARIABLES[v['variable']]} {v['ganancia']:.2f}" for v in res.voi) or "—"))
        st.dataframe(pd.DataFrame([{"Paso": i, "Herramienta": p.herramienta, "Resultado": p.detalle, "ms": round(p.ms)}
                                   for i, p in enumerate(inf.pasos, 1)]), hide_index=True, width="stretch")
        if inf.explicacion:
            st.markdown(texto_explicacion(inf.explicacion))
        st.info(inf.resumen)


def pantalla_triaje():
    ss = st.session_state
    if ss.pop("reset_form", False):          # formulario limpio tras registrar (antes de crear los widgets)
        for k in ("f_texto", "f_nombre"):
            ss[k] = ""
        for k in ("f_sbp", "f_dbp", "f_hr", "f_rr", "f_bt", "f_sat"):
            ss[k] = None
        for k in [k for k in ss if k.startswith("flag_")]:
            ss[k] = False
    st.header("Triaje del paciente")
    st.caption("Ingrese los datos del paciente para obtener el nivel KTAS sugerido.")
    franja_atencion()
    for k, v in {"f_sexo": 1, "f_edad": 40, "f_trauma": 1, "f_motivo": None,
                 "f_mental": 1, "f_dolor": 0, "f_nrs": 0, "f_sbp": None, "f_dbp": None, "f_hr": None,
                 "f_rr": None, "f_bt": None, "f_sat": None, "f_texto": ""}.items():
        ss.setdefault(k, v)
    if TECNICO:
        st.selectbox("Cargar un caso de ejemplo (opcional)", [None] + list(EJEMPLOS), key="ejemplo",
                     on_change=aplicar_ejemplo, format_func=lambda k: "— ingresar manualmente —" if k is None else k)

    izq, der = st.columns([1.5, 1], gap="large")
    with izq:
        a, b, c = st.columns(3)
        a.selectbox("Sexo", [1, 2], format_func=SEXO.get, key="f_sexo")
        b.number_input("Edad (años)", 0, 110, step=1, key="f_edad")
        c.selectbox("¿Trauma / lesión?", [1, 2], format_func=lambda v: "No" if v == 1 else "Sí", key="f_trauma")
        e, f, g, h = st.columns(4)
        e.selectbox("Motivo de consulta", CATEGORIAS, format_func=ETIQUETA_MOTIVO.get, key="f_motivo", index=None, placeholder="Seleccione")
        f.selectbox("Estado mental", list(MENTAL), format_func=MENTAL.get, key="f_mental",
                    help="Alerta, responde a la Voz, responde al Dolor, No responde.")
        g.selectbox("¿Dolor?", [0, 1], format_func=lambda v: "No" if v == 0 else "Sí", key="f_dolor")
        h.slider("Intensidad del dolor (0–10)", 0, 10, key="f_nrs", disabled=ss.f_dolor == 0)
        st.text_input("Lo que refiere el paciente (opcional)", key="f_texto",
                      placeholder="Ej.: dolor de pecho desde ayer, sin fiebre")
        st.markdown("**Signos vitales** — anote los que tenga; no hace falta esperar por todos")
        v1, v2, v3, v4, v5, v6 = st.columns(6)
        v1.number_input("PAS (mmHg)", 30, 300, step=1, key="f_sbp", value=None, placeholder="120", help="Presión sistólica (el número alto).")
        v2.number_input("PAD (mmHg)", 10, 200, step=1, key="f_dbp", value=None, placeholder="80", help="Presión diastólica (el número bajo).")
        v3.number_input("FC (lpm)", 10, 300, step=1, key="f_hr", value=None, placeholder="80", help="Frecuencia cardíaca.")
        v4.number_input("FR (rpm)", 2, 80, step=1, key="f_rr", value=None, placeholder="18", help="Frecuencia respiratoria.")
        v5.number_input("Temp (°C)", 25.0, 45.0, step=0.1, format="%.1f", key="f_bt", value=None, placeholder="36.6")
        v6.number_input("SpO₂ (%)", 1, 100, step=1, key="f_sat", value=None, placeholder="98", help="Saturación de oxígeno.")

    datos = datos_formulario()
    agente = crear_agente()
    with der:
        if ss.f_motivo is None:      # sin motivo de consulta no hay nada que evaluar: no se muestra ningún nivel
            return
        banderas = agente.leer_texto(ss.f_texto)
        descartadas = []
        for bnd in banderas:    # se aplican solas; el personal puede quitar una si es un falso positivo
            if not st.checkbox(f"Señal detectada: {bnd['etiqueta'].lower()} (“{bnd['cita']}”)", value=True, key=f"flag_{bnd['bandera']}"):
                descartadas.append(bnd["bandera"])
        sug = agente.sugerir_motivo(ss.f_texto)
        if sug and sug["categoria"] != datos["Chief_complain"]:     # solo puede subir el nivel; el personal puede quitarlo
            if not st.checkbox(f"El texto sugiere el motivo «{sug['etiqueta'].lower()}»; se usa si da un nivel más grave", value=True, key="flag_motivo_texto"):
                descartadas.append("motivo_texto")
        errores = [m for s, m in validar_signos(datos) if s == "error"]
        if errores:
            for m in errores:
                st.error(m)
            return
        inf = agente.procesar(datos, ss.f_texto, descartadas)
        res = inf.resultado
        st.markdown(badge_nivel(res.nivel_sistema), unsafe_allow_html=True)
        if len(res.conjunto) > 1:
            st.markdown(f'<div class="rango">Compatible con {rango_texto(res.conjunto)}; se atiende según el más grave posible dentro de lo razonable.</div>',
                        unsafe_allow_html=True)
        if res.motivos_reglas:
            st.error("**Alerta clínica:** " + ", ".join(res.motivos_reglas) + ".")
        if TECNICO:    # mensajes de calidad de datos y de "qué medir": solo para el equipo; el personal solo ve el resultado
            for m in [m for s, m in validar_signos(datos) if s == "aviso"]:
                st.warning(m)
            if inf.medir_primero:
                st.info(f"Si puede, mida primero: **{inf.medir_primero['etiqueta']}**. Es lo que más afina el nivel.")
            for ct in inf.contradicciones:
                st.warning(ct["mensaje"])
            if res.faltantes:
                st.caption("Sin medir: " + ", ".join(NOMBRES_VARIABLES[c] for c in res.faltantes) + ". El nivel se ajustará cuando los registre.")
        st.text_input("Nombre del paciente (opcional)", key="f_nombre")
        if st.button("Registrar paciente", type="primary"):
            nombre = ss.get("f_nombre", "").strip()
            pid = db.registrar_paciente(nombre, datos, res, extra={"banderas": inf.banderas_aplicadas,
                                                                    "contradicciones": [c["codigo"] for c in inf.contradicciones]})
            ss["flash"] = [f"✅ {nombre or db.codigo_paciente(pid)} registrado en la cola."]
            ss["ir_a"] = "Cola de atención"
            ss["alertas_t"] = None
            ss["reset_form"] = True
            st.rerun()
    if TECNICO:
        panel_razonamiento(inf)


# ----------------------------------------------------------------------------- pantalla 2: cola
def formulario_reevaluacion(p: dict):
    pid, d = p["id"], p["datos"]

    def ini(k, tipo=int):
        return None if pd.isna(d.get(k)) else tipo(d[k])
    with st.form(f"re_form_{pid}"):
        st.caption("Registre los signos vitales nuevos (deje en blanco lo que no mida).")
        a, b, c = st.columns(3)
        mental = a.selectbox("Estado mental", list(MENTAL), index=list(MENTAL).index(d["Mental"]),
                             format_func=MENTAL.get, key=f"re{pid}_mental")
        dolor = b.selectbox("¿Dolor?", [0, 1], index=int(d["Pain"]), format_func=lambda v: "No" if v == 0 else "Sí", key=f"re{pid}_dolor")
        nrs = c.slider("Dolor 0–10", 0, 10, int(d["NRS_pain"] or 0), key=f"re{pid}_nrs")
        v1, v2, v3 = st.columns(3)
        sbp = v1.number_input("PAS", 30, 300, ini("SBP"), key=f"re{pid}_sbp")
        dbp = v2.number_input("PAD", 10, 200, ini("DBP"), key=f"re{pid}_dbp")
        hr = v3.number_input("FC", 10, 300, ini("HR"), key=f"re{pid}_hr")
        v4, v5, v6 = st.columns(3)
        rr = v4.number_input("FR", 2, 80, ini("RR"), key=f"re{pid}_rr")
        bt = v5.number_input("Temp °C", 25.0, 45.0, ini("BT", float), step=0.1, format="%.1f", key=f"re{pid}_bt")
        sat = v6.number_input("SpO₂ %", 1, 100, ini("Saturation"), key=f"re{pid}_sat")
        go = st.form_submit_button("Reevaluar", type="primary")
    if go:
        nuevos = dict(d, Mental=mental, Pain=dolor, NRS_pain=nrs if dolor == 1 else 0, SBP=_nan(sbp), DBP=_nan(dbp),
                      HR=_nan(hr), RR=_nan(rr), BT=_nan(bt), Saturation=_nan(sat))
        err = [m for s, m in validar_signos(nuevos) if s == "error"]
        if err:
            for m in err:
                st.error(m)
            return
        res = modelo.evaluar(nuevos)
        info = db.reevaluar(pid, nuevos, res)
        previo, nuevo = info["nivel_previo"], info["nivel_final"]
        if info["propuesta"]:
            msg = f"⚠️ **{p['nombre']}**: el sistema propone subir de KTAS {previo} a **KTAS {info['propuesta']['nivel']}** (aplicado provisionalmente). Confirme o rechace."
        elif info["sugiere_bajar"]:
            msg = f"ℹ️ {p['nombre']}: los nuevos datos sugieren KTAS {info['sugiere_bajar']}. Se mantiene KTAS {nuevo} hasta que el personal lo confirme."
        else:
            msg = f"{p['nombre']}: se mantiene en KTAS {nuevo}."
        st.session_state["flash"] = [msg]
        st.rerun()


@st.fragment(run_every="30s")
def panel_cola():
    for m in st.session_state.pop("flash", []):
        st.info(m)
    ahora = db.ahora_utc()
    cola = ordenar_cola(db.pacientes_en_espera(), ahora)
    r = resumen_cola(cola)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("En espera", r["total"])
    m2.metric("Críticos (KTAS 1–2)", r["criticos"])
    m3.metric("Por vencer", r["por_vencer"])
    m4.metric("Tiempo vencido", r["vencidos"])
    m5.metric("Atendidos", db.contar_atendidos())
    st.caption(f"Actualizado a las {hora_local(ahora)} (se refresca solo cada 30 s). "
               "KTAS 1 y 2 siempre primero; el resto, por cercanía a su tiempo máximo, que se acorta si hay riesgo de que el paciente esté más grave.")
    if not cola:
        st.info("La cola está vacía. Registre un paciente en «Triaje del paciente».")
        return
    for p in cola:
        n = p["nivel"]
        with st.container(border=True):
            c0, c1, c2, c3 = st.columns([0.5, 3.2, 2.4, 1.6], vertical_alignment="center")
            c0.markdown(f'<span class="pos" style="background:{COLOR[n]};color:{TEXTO_SOBRE[n]}">{p["posicion"]}</span>', unsafe_allow_html=True)
            chips = ""
            if p["estado"] == "vencido":
                chips += '<span class="chip chip-rojo">TIEMPO VENCIDO</span>'
            elif p["estado"] == "por vencer":
                chips += '<span class="chip chip-amar">por vencer</span>'
            if p["propuesta_pendiente"]:
                chips += f'<span class="chip chip-rojo">⚠ subida a KTAS {p["propuesta_pendiente"]} por confirmar</span>'
            elif p["deterioro"]:
                chips += '<span class="chip chip-rojo">⚠ empeoró</span>'
            if p["nivel_manual"] is not None:
                chips += '<span class="chip chip-verde">revisado por personal</span>'
            if p["faltantes"]:
                chips += '<span class="chip chip-azul">faltan signos</span>'
            if n > 1 and p.get("minutos_desde_eval", 0) >= vigia.INTERVALO_REEVALUACION_MIN[n]:
                chips += '<span class="chip chip-amar">medir de nuevo</span>'
            d = p["datos"]
            motivo = ETIQUETA_MOTIVO.get(d["Chief_complain"], d["Chief_complain"])
            rango = rango_texto(p["conjunto"]) if len(p["conjunto"]) > 1 else ""
            c1.markdown(
                f'<b style="font-size:1.05rem">{p["nombre"]}</b> &nbsp;<span style="color:{COLOR[n]};font-weight:800">KTAS {n}</span> '
                f'<span style="opacity:.7">· {NOMBRE_NIVEL[n]}</span><br>'
                f'<span style="opacity:.8;font-size:.85rem">{motivo} · {d["Age"]} años · SpO₂ {fmt(d["Saturation"], "{:.0f} %")} · '
                f'FC {fmt(d["HR"])} · PAS {fmt(d["SBP"])}</span><br>{chips}', unsafe_allow_html=True)
            obj = p["plazo_efectivo_min"]
            if n == 1:
                c2.markdown("**Atención inmediata**")
            else:
                c2.progress(min(1.0, p["espera_min"] / max(obj, 1)), text=f"Espera {p['espera_min']:.0f} min / plazo {obj:.0f} min")
            c2.caption(f"Llegada {hora_local(p['llegada'])}" + (f" · compatible con {rango}" if rango else ""))
            with c3:
                if st.button("✔ Atendido", key=f"at_{p['id']}", width="stretch"):
                    db.marcar_atendido(p["id"])
                    st.rerun()
                with st.popover("Reevaluar", width="stretch"):
                    formulario_reevaluacion(p)
            if p["propuesta_pendiente"] or p["sugiere_bajar"]:
                q = st.columns([3, 1, 1], vertical_alignment="center")
                if p["propuesta_pendiente"]:
                    q[0].markdown(f"**El sistema propone subir a KTAS {p['propuesta_pendiente']}** (ya aplicado de forma provisional).")
                    ok_txt, no_txt = "Confirmar", "Rechazar"
                else:
                    q[0].markdown(f"**Los nuevos datos sugieren bajar a KTAS {p['sugiere_bajar']}.** El sistema no baja solo el nivel.")
                    ok_txt, no_txt = "Bajar", "Mantener"
                if q[1].button(ok_txt, key=f"ok_{p['id']}", width="stretch"):
                    db.resolver_propuesta(p["id"], True); st.rerun()
                if q[2].button(no_txt, key=f"no_{p['id']}", width="stretch"):
                    db.resolver_propuesta(p["id"], False); st.rerun()
            with st.expander("Detalle y historial"):
                st.write(f"Modelo: KTAS {p['nivel_modelo']} ({p['confianza']:.0%}) · reglas: " + (", ".join(p["motivos"]) if p["motivos"] else "ninguna"))
                if p["motivo_manual"]:
                    st.write(f"Decisión del personal: KTAS {p['nivel_manual']} — {p['motivo_manual']}")
                hist = db.historial(p["id"])
                st.dataframe(pd.DataFrame([{
                    "Hora": hora_local(datetime.fromisoformat(h["fecha"])), "KTAS": h["nivel_final"], "PAS": fmt(h["datos"]["SBP"]),
                    "FC": fmt(h["datos"]["HR"]), "FR": fmt(h["datos"]["RR"]), "Temp": fmt(h["datos"]["BT"], "{:.1f}"),
                    "SpO₂": fmt(h["datos"]["Saturation"]),
                } for h in hist]), hide_index=True, width="stretch")


def pantalla_cola():
    st.header("Cola de atención")
    panel_cola()


# ----------------------------------------------------------------------------- pantalla técnica
def pantalla_metricas():
    st.header("Métricas y simulación (vista técnica)")
    st.warning("Las métricas del modelo vienen del dataset de prueba; la simulación de la cola usa supuestos sintéticos. "
               "Ninguna de las dos demuestra eficacia clínica.")
    ruta = DIR_MODELOS / "metricas_nucleo.json"
    if ruta.exists():
        m = json.loads(ruta.read_text(encoding="utf-8"))
        st.subheader("Decisión con signos vitales faltantes (conjunto de prueba)")
        st.dataframe(pd.DataFrame(m["prueba_por_signos_vitales_faltantes"]).T.round(3), width="stretch")
        st.subheader("Valor de la información (2 signos faltantes)")
        st.dataframe(pd.DataFrame(m["valor_informacion_2_faltantes"]).T.round(3) if False else
                     pd.DataFrame({k: v for k, v in m["valor_informacion_2_faltantes"].items() if isinstance(v, dict)}).T.round(3), width="stretch")
    sim = ROOT / "docs" / "simulacion_montecarlo.json"
    if sim.exists():
        s = json.loads(sim.read_text(encoding="utf-8"))
        st.subheader("Simulación Monte Carlo de políticas de cola (sintética)")
        esc = st.selectbox("Escenario", list(s))
        st.dataframe(pd.DataFrame(s[esc]).T.round(1), width="stretch")


# ----------------------------------------------------------------------------- navegación
PAGINAS = {"Triaje del paciente": pantalla_triaje, "Cola de atención": pantalla_cola}
if TECNICO:
    PAGINAS["Métricas y simulación"] = pantalla_metricas
ss = st.session_state
ss.setdefault("pagina", "Triaje del paciente")
if "ir_a" in ss:
    ss["pagina"] = ss.pop("ir_a")
try:
    _bd = db.estado()
except Exception as _e:
    _bd = {"motor": "no disponible", "persistente": False, "configurado_supabase": False, "error": str(_e)[:200]}
with st.sidebar:
    st.title("Triaje · Urgencias")
    st.radio("Pantalla", list(PAGINAS), key="pagina", label_visibility="collapsed" if not TECNICO else "visible")
    if TECNICO:
        st.divider()
        st.markdown("**Demostración**")
        if st.button("Cargar casos de ejemplo en la cola", width="stretch"):
            n = cargar_cola_demo(modelo)
            ss["flash"] = [f"Se cargaron {n} pacientes de ejemplo con distintos tiempos de espera."]
            ss["ir_a"] = "Cola de atención"
            st.rerun()
        if st.button("Vaciar la cola", width="stretch"):
            db.vaciar()
            ss["flash"] = ["La cola se vació."]
            st.rerun()
        if clave_llm():
            st.toggle("Mejorar el resumen con IA generativa", key="usar_llm",
                      help="Envía el texto del resumen (sin nombre del paciente) a un LLM solo para mejorar la redacción.")
        st.divider()
        st.caption(f"Base de datos: {_bd['motor']}" + ("" if _bd["persistente"] else " (temporal)"))
        st.caption("⚠ Demo con datos ficticios. No ingrese datos reales de pacientes.")
    if _bd["configurado_supabase"] and not _bd["persistente"]:
        st.warning("No se pudo conectar a la base de datos: los datos son temporales.", icon="⚠️")
        if TECNICO:
            with st.expander("Detalle del error"):
                st.code(_bd["error"] or "sin detalle")

if not ss.get("demo_revisada"):
    ss["demo_revisada"] = True
    try:
        _n = sembrar_si_vacia(modelo)
        if _n and TECNICO:
            ss.setdefault("flash", []).append(f"La cola estaba vacía: se cargaron {_n} pacientes ficticios de demostración.")
    except Exception:
        pass

PAGINAS[ss["pagina"]]()
