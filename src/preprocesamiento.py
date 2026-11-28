"""Preprocesamiento clínico del sistema de triaje.

Replica la lógica del notebook (secciones 3.2 y 3.3) en funciones reutilizables,
de modo que el entrenamiento, la app y las pruebas usen exactamente las mismas reglas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Variables de entrada del modelo (orden fijo: el modelo se entrenó con este orden)
COLUMNAS_MODELO = [
    "Sex", "Age", "Injury", "Chief_complain", "Mental", "Pain",
    "NRS_pain", "SBP", "DBP", "HR", "RR", "BT", "Saturation",
]
NUMERICAS = ["Age", "SBP", "DBP", "HR", "RR", "BT", "Saturation", "NRS_pain"]
FEATURES = COLUMNAS_MODELO            # nombres usados por modelo.py y la app
NUMERIC_FEATURES = NUMERICAS
NOMBRES_VARIABLES = {
    "Sex": "Sexo", "Age": "Edad", "Injury": "Trauma",
    "Chief_complain": "Motivo de consulta", "Mental": "Estado mental", "Pain": "Dolor",
    "NRS_pain": "Intensidad del dolor", "SBP": "Presión sistólica", "DBP": "Presión diastólica",
    "HR": "Frecuencia cardíaca", "RR": "Frecuencia respiratoria", "BT": "Temperatura",
    "Saturation": "Saturación de oxígeno",
}
SIGNOS_VITALES = ["SBP", "DBP", "HR", "RR", "BT", "Saturation"]
OBJETIVO = "KTAS_expert"

# Columnas que se eliminan: metadata o información que solo existe DESPUÉS del triaje (fuga de datos)
COLUMNAS_FUGA = [
    "Record_ID", "Group", "Arrival mode", "Patients number per hour", "Diagnosis in ED", "Disposition",
    "Length of stay_min", "KTAS duration_min", "Error_group", "mistriage", "_Data_type",
]

# Rangos fisiológicos usados para filtrar outliers al ENTRENAR (sección 3.2 del informe)
RANGOS_FISIOLOGICOS = {
    "Saturation": (50, 100), "HR": (30, 250), "SBP": (50, 250),
    "DBP": (30, 150), "RR": (5, 60), "BT": (30, 43),
}

categorias_clinicas = {
    "cardiaco": ["palpitation", "tachycardia", "blood pressure, low", "hypertension", "post-cpr", "cpr"],
    "respiratorio": ["dyspnea", "orthopnea", "desaturation", "hyperventilation", "ptx", "pneumothorax", "hemoptysis", "blood tinged sputum", "cough", "hiccup"],
    "neurologico": ["weakness", "hemiparesis", "monoparesis", "paraparesis", "dysarthria", "aphasia", "numbness", "paresthesia", "facial palsy", "mental change", "mental confusion", "confused mental", "confusion mentality", "confuse mentality", "altered mentality", "altered mental", "drowsy mentality", "amnesia", "diplopia", "sensory", "confusion state", "delirium"],
    "convulsion_sincope_vertigo": ["seizure", "convulsion", "sezure", "syncope", "loc", "loss of consciousness", "dizziness", "vertigo", "light headness", "involuntary movt"],
    "trauma_lesion": ["injury", "laceration", "open wound", "burn", "wound", "lac.", "trauma", "needle stick", "fracture", "lesion", "dislocation", "concussion", "sting"],
    "digestivo": ["vomiting", "nausea", "diarrhea", "hematemesis", "hematochezia", "melena", "v - vomiting", "d - diarrhea", "foreign body ingestion"],
    "sangrado": ["bleeding", "epistaxis", "nasal bleeding", "hematuria", "anal bleeding", "oral bleeding", "gingival bleeding", "vaginal spotting", "avf site bleeding"],
    "dolor_abdominal": ["abd pain", "abd. pain", "abdomen pain", "abdominal pain", "epigastric", "ruq", "rlq", "llq", "flank", "distension, abd", "abd. distension", "abdomen distension", "abdomen discomfort", "abdominal discomfort", "ascites tapping", "for a/tapping", "for ascites tapping", "pain, abdominal", "pain, abdomen", "periumbilical", "low abd", "distended"],
    "dolor_toracico": ["chest pain", "chest discomfort", "chest wall", "discomfort, chest", "pain, chest"],
    "cefalea": ["headache", "ha", "ha - headache", "h-headache", "head pain"],
    "dolor_musculoesqueletico": ["back pain", "backache", "lbp", "leg pain", "arm pain", "knee pain", "shoulder pain", "hip", "ankle", "wrist pain", "elbow pain", "finger pain", "toe pain", "testis pain", "tmj pain", "coccygeal", "myalgia", "joint pain", "pain, back", "pain, leg", "pain, arm", "pain, foot", "pain, neck", "neck pain", "pain, shoulder", "pain, tooth", "toothache", "tooth pain", "chin pain", "pain, facial", "buttock pain", "pain on knee", "general ache", "elbow painful", "leg swelling", "wrist swelling", "knee swelling", "thigh swelling", "foot swelling", "ankle swelling", "low back"],
    "ocular": ["ocular pain", "eye pain", "eye injury", "blurred vision", "visual disturbance", "visual acuity", "eye discomfort", "fb in eye", "eye foreign body", "eye trauma", "eyelid", "eyebrow", "eye"],
    "otorrinolaringologico": ["ear pain", "otalgia", "hearing loss", "nasal swelling", "throat pain", "sorethroat", "fb in pharynx", "fb in esophagus", "discomfort, throat", "foreign body sensation", "nasal injury", "foreign body in throat", "gingival", "dental", "mandibular", "foreign body sense"],
    "urinario": ["dysuria", "voiding", "urinary", "retention, bladder", "oliguria", "free voiding"],
    "dermatologico": ["skin rash", "urticaria", "urticarial", "skin defect", "skin eruption", "erythematous", "itching", "painful skin lesion", "skin lesion", "swelling", "edema", "cellulitis", "redness"],
    "psiquiatrico": ["suicidal", "depression", "mood depression", "anxiety", "hallucination", "delusional", "sexual violence", "sexual abuse", "behavior change"],
    "ginecologico": ["vaginal discharge", "pprom", "midmenstrual", "pelvic pain", "vaginal bleeding", "erection, penile", "scrotal pain"],
    "dispositivos_procedimientos": ["catheter removal", "ptbd", "avf malfunction", "perm cath", "peg tube", "for  iv injection", "for iv injection", "l-tube insertion", "for medication", "po medication", "medication", "for examination", "ct film copy", "copy", "abnormal lab", "anemia w/u"],
    "infeccioso_sistemico": ["fever", "f/c", "chill", "general weakness", "weakness", "decreased activity", "sleeping tendency", "alcohol", "drug intoxication", "di, drug", "drug allergy", "hypoglycemic", "high bsl", "chemical burn", "cold", "low hb", "arrest", "hyperkalemia", "bst"],
}


def clasificar_complaint(texto) -> str:
    """Agrupa el motivo de consulta (texto libre del dataset) en una categoría clínica."""
    t = str(texto).lower().strip()
    if "?" in t:
        return "dato_corrupto"
    for categoria, palabras_clave in categorias_clinicas.items():
        for p in palabras_clave:
            if p in t:
                return categoria
    return "otro"


def limpiar_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Pasos 2-7 de la sección 3.2. Devuelve el dataset limpio (sin normalizar) y las medianas usadas."""
    df = df.copy()
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "Record_ID"])
    df = df.drop(columns=COLUMNAS_FUGA, errors="ignore")
    df["Chief_complain"] = df["Chief_complain"].apply(clasificar_complaint)

    # Consistencia Pain / NRS_pain
    df.loc[df["Pain"] == 0, "NRS_pain"] = 0
    valida = (df["Pain"] == 1) & df["NRS_pain"].notna() & (df["NRS_pain"] > 0)
    mediana_nrs = float(df.loc[valida, "NRS_pain"].median())
    a_imputar = (df["Pain"] == 1) & (df["NRS_pain"].isna() | (df["NRS_pain"] == 0))
    df.loc[a_imputar, "NRS_pain"] = mediana_nrs

    # Outliers extremos
    for col, (mn, mx) in RANGOS_FISIOLOGICOS.items():
        df = df[df[col].isna() | ((df[col] >= mn) & (df[col] <= mx))]

    # Nulos en signos vitales -> mediana
    medianas = {}
    for col in SIGNOS_VITALES:
        medianas[col] = float(df[col].median())
        df[col] = df[col].fillna(medianas[col])
    medianas["NRS_pain"] = mediana_nrs
    return df, medianas


def codificar_motivo(serie: pd.Series, categorias: list[str]) -> pd.Series:
    """Categoría clínica (texto) -> código numérico. Lo desconocido pasa a 'otro'."""
    codigos = {c: i for i, c in enumerate(categorias)}
    return serie.map(lambda c: codigos.get(c, codigos.get("otro", 0))).astype(int)


def preparar_lote(df: pd.DataFrame, categorias: list[str], medianas: dict) -> pd.DataFrame:
    """Prepara un CSV/DataFrame externo para el modelo (pantalla de evaluación con casos históricos).

    Acepta el formato del dataset original (motivo en texto libre) o ya categorizado.
    Conserva TODAS las filas y su orden (la app alinea los resultados por posición): no elimina
    valores extremos, de eso se encargan las reglas clínicas y los costos asimétricos.
    Devuelve las columnas FEATURES con Chief_complain como nombre de categoría.
    """
    faltan = [c for c in FEATURES if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas obligatorias: {', '.join(faltan)}")
    out = df[FEATURES].copy().reset_index(drop=True)

    conocidas = set(categorias)
    desconocido = ~out["Chief_complain"].astype(str).isin(conocidas)
    out.loc[desconocido, "Chief_complain"] = out.loc[desconocido, "Chief_complain"].apply(clasificar_complaint)
    out["Chief_complain"] = out["Chief_complain"].where(out["Chief_complain"].isin(conocidas), "otro")

    for c in FEATURES:
        if c != "Chief_complain":
            out[c] = pd.to_numeric(out[c], errors="coerce")

    out.loc[out["Pain"] == 0, "NRS_pain"] = 0
    out.loc[(out["Pain"] == 1) & (out["NRS_pain"].isna() | (out["NRS_pain"] == 0)), "NRS_pain"] = medianas["NRS_pain"]
    for col in SIGNOS_VITALES:
        out[col] = out[col].fillna(medianas[col])

    basicas = ["Sex", "Age", "Injury", "Mental", "Pain"]
    n_mal = int(out[basicas].isna().any(axis=1).sum())
    if n_mal:
        raise ValueError(f"{n_mal} fila(s) sin datos básicos (sexo, edad, trauma, estado mental o dolor).")
    return out


# ---------------------------------------------------------------------------------------------
# Validación de los datos de ingreso (formulario)
# ---------------------------------------------------------------------------------------------
# Fuera de este rango el valor es fisiológicamente imposible: casi seguro es un error de digitación.
RANGOS_POSIBLES = {
    "Age": (0, 120), "SBP": (30, 300), "DBP": (10, 200), "HR": (10, 300),
    "RR": (2, 80), "BT": (25.0, 45.0), "Saturation": (1, 100), "NRS_pain": (0, 10),
}
# Rango con el que se entrenó el modelo: fuera de él, el modelo extrapola y no es fiable.
RANGOS_ENTRENAMIENTO = {
    "Age": (16, 100), "SBP": (50, 250), "DBP": (30, 150), "HR": (30, 250),
    "RR": (5, 60), "BT": (30.0, 43.0), "Saturation": (50, 100),
}
# Valores posibles pero extremos: se pide confirmar la digitación (no bloquea).
RANGOS_EXTREMOS = {
    "SBP": (60, 240), "DBP": (35, 140), "HR": (35, 220), "RR": (6, 50), "BT": (33.0, 41.5), "Saturation": (70, 100),
}


def _hay(p, col) -> bool:
    v = p.get(col)
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def validar_signos(p) -> list[tuple[str, str]]:
    """Valida los datos de ingreso. Devuelve [(severidad, mensaje)] con severidad 'error' o 'aviso'.

    - error: valor imposible o faltante; bloquea el registro.
    - aviso: valor posible pero fuera de lo que el modelo conoce (p. ej. SpO2 < 50 %, edad < 16).
      No bloquea: las reglas clínicas siguen aplicándose y se recomienda confirmar el dato.
    """
    msgs: list[tuple[str, str]] = []
    for col, (mn, mx) in RANGOS_POSIBLES.items():
        v = p.get(col)
        etiqueta = NOMBRES_VARIABLES.get(col, col)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            if col not in SIGNOS_VITALES and col != "NRS_pain":      # los signos vitales pueden faltar: el sistema razona sin ellos
                msgs.append(("error", f"Falta el dato: {etiqueta}."))
        elif not (mn <= v <= mx):
            msgs.append(("error", f"{etiqueta} = {v} es imposible (rango válido {mn}–{mx}). Revise la digitación."))
    if any(s == "error" for s, _ in msgs):
        return msgs
    if _hay(p, "SBP") and _hay(p, "DBP") and p["SBP"] <= p["DBP"]:
        msgs.append(("error", "La presión sistólica debe ser mayor que la diastólica."))
        return msgs
    for col, (mn, mx) in RANGOS_ENTRENAMIENTO.items():
        if not _hay(p, col):
            continue
        if col in RANGOS_EXTREMOS and mn <= p[col] <= mx and not (RANGOS_EXTREMOS[col][0] <= p[col] <= RANGOS_EXTREMOS[col][1]):
            msgs.append(("aviso", f"{NOMBRES_VARIABLES[col]} = {p[col]} es un valor extremo. Confirme que está bien "
                                  "digitado; si es correcto, las reglas clínicas lo elevarán de prioridad."))
        if not (mn <= p[col] <= mx):
            msgs.append(("aviso", f"{NOMBRES_VARIABLES[col]} = {p[col]} está fuera del rango con el que se entrenó "
                                  f"el modelo ({mn}–{mx}): su predicción no es fiable. Se aplican las reglas clínicas; "
                                  "confirme el dato y use su criterio."))
    return msgs
