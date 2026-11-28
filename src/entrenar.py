"""Entrena el modelo y exporta los artefactos que usa la app.

Uso:
    python -m src.entrenar --datos ruta/dataset_7129_sintetico_v2.xlsx

Reproduce el notebook: mismo preprocesamiento, misma partición 70/15/15 estratificada
(semilla 42) y mismo Random Forest (300 árboles, class_weight="balanced").
Genera: models/modelo_rf.joblib, models/scaler.joblib, models/metadata.json y
data/muestra_prueba.csv (conjunto de prueba SIN normalizar, para la pantalla de evaluación).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             mean_absolute_error, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.preprocesamiento import (COLUMNAS_MODELO, NUMERICAS, OBJETIVO, codificar_motivo,
                                  limpiar_dataset)
from src.reglas import regla_nivel_lote

RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 42


def metricas(y_real_1a5, proba, df_raw, umbral=0.60) -> dict:
    """Métricas del modelo solo y del sistema completo (modelo + reglas + revisión humana)."""
    pred = proba.argmax(1) + 1
    conf = proba.max(1)
    reg = regla_nivel_lote(df_raw)
    final = np.minimum(pred, reg)
    revision = (conf < umbral) & (reg == 5)
    auto = ~revision
    grave = y_real_1a5 <= 2
    return {
        "n": int(len(y_real_1a5)),
        "accuracy": float(accuracy_score(y_real_1a5, pred)),
        "accuracy_balanceada": float(balanced_accuracy_score(y_real_1a5, pred)),
        "precision_macro": float(precision_score(y_real_1a5, pred, average="macro")),
        "recall_macro": float(recall_score(y_real_1a5, pred, average="macro")),
        "f1_macro": float(f1_score(y_real_1a5, pred, average="macro")),
        "kappa_cuadratico": float(cohen_kappa_score(y_real_1a5, pred, weights="quadratic")),
        "error_medio_niveles": float(mean_absolute_error(y_real_1a5, pred)),
        "acierto_mas_menos_1": float((np.abs(pred - y_real_1a5) <= 1).mean()),
        "auc_roc_ovr": float(roc_auc_score(y_real_1a5 - 1, proba, multi_class="ovr", average="macro")),
        "subtriaje_modelo": float((pred > y_real_1a5).mean()),
        "sobretriaje_modelo": float((pred < y_real_1a5).mean()),
        "graves_detectados_modelo": float((pred[grave] <= 2).mean()),
        "accuracy_modelo_reglas": float(accuracy_score(y_real_1a5, final)),
        "subtriaje_modelo_reglas": float((final > y_real_1a5).mean()),
        "sobretriaje_modelo_reglas": float((final < y_real_1a5).mean()),
        "graves_detectados_modelo_reglas": float((final[grave] <= 2).mean()),
        "reglas_activadas_pct": float((reg < 5).mean()),
        "revision_humana_pct": float(revision.mean()),
        "accuracy_decisiones_automaticas": float(accuracy_score(y_real_1a5[auto], final[auto])),
        "accuracy_casos_derivados": float(accuracy_score(y_real_1a5[revision], final[revision])) if revision.any() else None,
    }


def main(ruta_datos: Path, salida: Path = RAIZ) -> dict:
    df = pd.read_excel(ruta_datos, sheet_name="Dataset_7129")
    filas_entrada = len(df)
    df, medianas = limpiar_dataset(df)

    categorias = sorted(df["Chief_complain"].unique())      # mismo orden que .astype("category")
    df["Chief_complain_txt"] = df["Chief_complain"]
    df["Chief_complain"] = codificar_motivo(df["Chief_complain"], categorias)

    X = df[COLUMNAS_MODELO + ["Chief_complain_txt"]]
    y = df[OBJETIVO]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEMILLA)
    X_te, X_va, y_te, y_va = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEMILLA)

    scaler = StandardScaler().fit(X_tr[NUMERICAS])        # el scaler se ajusta SOLO con train

    def escalar(X_):
        Z = X_[COLUMNAS_MODELO].copy()
        Z[NUMERICAS] = scaler.transform(Z[NUMERICAS])
        return Z

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEMILLA, n_jobs=-1)
    rf.fit(escalar(X_tr), y_tr - 1)

    resultados = {}
    for nombre, X_, y_ in [("validacion", X_va, y_va), ("prueba", X_te, y_te)]:
        proba = rf.predict_proba(escalar(X_))
        raw = X_[COLUMNAS_MODELO]
        resultados[nombre] = metricas(y_.to_numpy(), proba, raw)

    importancia = dict(sorted(zip(COLUMNAS_MODELO, map(float, rf.feature_importances_)), key=lambda kv: -kv[1]))

    (salida / "models").mkdir(exist_ok=True)
    joblib.dump(rf, salida / "models" / "modelo_rf.joblib", compress=3)
    joblib.dump(scaler, salida / "models" / "scaler.joblib")

    metadata = {
        "creado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versiones": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "modelo": {"tipo": "RandomForestClassifier", "n_estimators": 300,
                   "class_weight": "balanced", "random_state": SEMILLA},
        "umbral_confianza": 0.60,
        "columnas": COLUMNAS_MODELO,
        "numericas": NUMERICAS,
        "medianas": medianas,
    }
    (salida / "models" / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (salida / "models" / "mapa_categorias.json").write_text(
        json.dumps(dict(enumerate(categorias)), indent=2, ensure_ascii=False), encoding="utf-8")

    # Métricas en el formato que lee la pantalla "Acerca del modelo"
    pr_te = rf.predict_proba(escalar(X_te)); pred_te = pr_te.argmax(1) + 1
    yt = y_te.to_numpy()
    p, v = resultados["prueba"], resultados["validacion"]
    claves = ["accuracy", "accuracy_balanceada", "precision_macro", "recall_macro", "f1_macro",
              "kappa_cuadratico", "error_medio_niveles", "acierto_mas_menos_1", "auc_roc_ovr"]
    metricas_app = {
        "validacion": {k: v[k] for k in claves},
        "prueba": {k: p[k] for k in claves},
        "sistema": {
            "casos_prueba": p["n"],
            "accuracy_solo_modelo": p["accuracy"],
            "accuracy_modelo_reglas": p["accuracy_modelo_reglas"],
            "subtriaje_graves_solo_modelo": 1 - p["graves_detectados_modelo"],
            "subtriaje_graves_modelo_reglas": float(((np.minimum(pred_te, regla_nivel_lote(X_te[COLUMNAS_MODELO])) > yt) & (yt <= 2)).sum() / (yt <= 2).sum()),
            "reglas_activadas": p["reglas_activadas_pct"],
            "derivados_revision_humana": p["revision_humana_pct"],
            "accuracy_decisiones_automaticas": p["accuracy_decisiones_automaticas"],
            "accuracy_casos_derivados": p["accuracy_casos_derivados"],
        },
        "por_nivel": {str(k): {"casos": int((yt == k).sum()), "recall": float((pred_te[yt == k] == k).mean())} for k in range(1, 6)},
        "importancias": importancia,
        "filas": {"total": int(len(df)), "train": int(len(X_tr)), "prueba": int(len(X_te)), "validacion": int(len(X_va))},
    }
    (salida / "models" / "metricas.json").write_text(json.dumps(metricas_app, indent=2, ensure_ascii=False), encoding="utf-8")

    muestra = X_te[COLUMNAS_MODELO].copy()
    muestra["Chief_complain"] = X_te["Chief_complain_txt"]
    muestra[OBJETIVO] = y_te
    (salida / "data").mkdir(exist_ok=True)
    muestra.reset_index(drop=True).to_csv(salida / "data" / "muestra_prueba.csv", index=False)
    return {**metadata, "categorias_motivo": categorias, "metricas": metricas_app}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, required=True, help="dataset_7129_sintetico_v2.xlsx")
    args = ap.parse_args()
    meta = main(args.datos)
    print(json.dumps(meta["metricas"]["prueba"], indent=2))
    print("Artefactos guardados en models/ y data/muestra_prueba.csv")
