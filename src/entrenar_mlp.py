"""Red neuronal (MLP) frente al Random Forest, con los MISMOS datos y la MISMA partición.

Uso (requiere PyTorch; solo desarrollo/Colab):
    python -m src.entrenar_mlp --datos ruta/dataset_7129_sintetico_v2.xlsx

Entrenamiento por retropropagación (backpropagation) con descenso de gradiente (AdamW). Entradas:
variables numéricas normalizadas + variables categóricas en one-hot. Se elige la época con menor
pérdida de VALIDACIÓN (parada temprana); el conjunto de PRUEBA solo se usa al final.
Escribe models/metricas_dl.json con la comparación MLP vs Random Forest (conjunto de prueba).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.entrenar import SEMILLA, metricas
from src.reglas import regla_nivel_lote
from src.preprocesamiento import COLUMNAS_MODELO, NUMERICAS, OBJETIVO, codificar_motivo, limpiar_dataset

RAIZ = Path(__file__).resolve().parents[1]
CATEGORICAS = ["Sex", "Injury", "Mental", "Pain", "Chief_complain"]


def principal(ruta_datos: Path, salida: Path = RAIZ, epocas: int = 400) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(SEMILLA)
    np.random.seed(SEMILLA)
    df = pd.read_excel(ruta_datos, sheet_name="Dataset_7129")
    df, _ = limpiar_dataset(df)                           # Chief_complain ya es la categoría (texto)
    df["Chief_complain"] = codificar_motivo(df["Chief_complain"], sorted(df["Chief_complain"].unique()))   # igual que el Random Forest
    X, y = df[COLUMNAS_MODELO], df[OBJETIVO]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEMILLA)
    X_te, X_va, y_te, y_va = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEMILLA)

    scaler = StandardScaler().fit(X_tr[NUMERICAS])
    niveles = {c: sorted(X[c].unique()) for c in CATEGORICAS}

    def matriz(X_):
        partes = [scaler.transform(X_[NUMERICAS].astype(float))]
        for c in CATEGORICAS:
            partes.append((X_[c].to_numpy()[:, None] == np.array(niveles[c])[None, :]).astype(float))
        return torch.tensor(np.hstack(partes), dtype=torch.float32)

    Xtr, Xva, Xte = matriz(X_tr), matriz(X_va), matriz(X_te)
    ytr, yva = torch.tensor(y_tr.to_numpy() - 1), torch.tensor(y_va.to_numpy() - 1)

    red = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 5))
    conteo = np.bincount(ytr.numpy(), minlength=5)
    pesos = torch.tensor(len(ytr) / (5 * np.maximum(conteo, 1)), dtype=torch.float32)   # como class_weight="balanced"
    perdida = nn.CrossEntropyLoss(weight=pesos)
    opt = torch.optim.AdamW(red.parameters(), lr=2e-3, weight_decay=1e-3)

    mejor, mejor_estado, sin_mejora, curva = float("inf"), None, 0, []
    for ep in range(epocas):
        red.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            perdida(red(Xtr[b]), ytr[b]).backward()
            opt.step()
        red.eval()
        with torch.no_grad():
            lv = float(perdida(red(Xva), yva))
        curva.append(lv)
        if lv < mejor - 1e-4:
            mejor, sin_mejora = lv, 0
            mejor_estado = {k: v.clone() for k, v in red.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= 15:
                break
    red.load_state_dict(mejor_estado)
    red.eval()
    with torch.no_grad():
        proba = torch.softmax(red(Xte), -1).numpy()
    mlp = metricas(y_te.to_numpy(), proba, X_te)

    # --- Exportar la red para ejecutarla con NumPy en la app (sin PyTorch) ---------------------
    capas = [m for m in red if isinstance(m, nn.Linear)]
    pesos = {}
    for i, c in enumerate(capas, 1):
        pesos[f"w{i}"] = c.weight.detach().numpy().T.astype(np.float32)
        pesos[f"b{i}"] = c.bias.detach().numpy().astype(np.float32)
    np.savez_compressed(salida / "models" / "mlp_triaje.npz", **pesos)
    (salida / "models" / "mlp_triaje.json").write_text(json.dumps({
        "numericas": NUMERICAS, "categoricas": CATEGORICAS,
        "niveles": {c: [int(v) for v in niveles[c]] for c in CATEGORICAS},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Segunda opinión: ¿cuánto aporta que la red neuronal discrepe del Random Forest? --------
    yt = y_te.to_numpy()
    X_te_esc = X_te.copy()
    X_te_esc[NUMERICAS] = scaler.transform(X_te[NUMERICAS])
    proba_rf = joblib.load(salida / "models" / "modelo_rf.joblib").predict_proba(X_te_esc[COLUMNAS_MODELO])
    pred_rf, pred_mlp = proba_rf.argmax(1) + 1, proba.argmax(1) + 1
    pred_prom = (proba_rf + proba).argmax(1) + 1
    acuerdo = pred_rf == pred_mlp
    err_rf = pred_rf != yt
    consenso = {
        "acuerdo_pct": float(acuerdo.mean()),
        "accuracy_rf_cuando_hay_acuerdo": float((pred_rf[acuerdo] == yt[acuerdo]).mean()),
        "accuracy_rf_cuando_hay_desacuerdo": float((pred_rf[~acuerdo] == yt[~acuerdo]).mean()),
        "errores_rf_detectados_por_desacuerdo": float((err_rf & ~acuerdo).sum() / max(err_rf.sum(), 1)),
        "accuracy_promedio_rf_mlp": float(accuracy_score(yt, pred_prom)),
        "f1_macro_promedio_rf_mlp": float(f1_score(yt, pred_prom, average="macro")),
    }
    # A nivel de sistema (modelo + reglas): ¿qué cambia al derivar también los desacuerdos a revisión humana?
    reg = regla_nivel_lote(X_te)
    final = np.minimum(pred_rf, reg)
    rev_sin = (proba_rf.max(1) < 0.60) & (reg == 5)                 # sistema original (informe)
    rev_con = rev_sin | (~acuerdo & (reg == 5))                     # con segunda opinión
    for nombre, rev in (("sin_segunda_opinion", rev_sin), ("con_segunda_opinion", rev_con)):
        auto = ~rev
        err = final != yt
        consenso[nombre] = {
            "derivados_a_revision_pct": float(rev.mean()),
            "accuracy_decisiones_automaticas": float((final[auto] == yt[auto]).mean()),
            "errores_del_sistema_que_quedan_en_derivados": float((err & rev).sum() / max(err.sum(), 1)),
        }

    rf = json.loads((salida / "models" / "metricas.json").read_text())["prueba"]
    claves = ["accuracy", "f1_macro", "kappa_cuadratico", "auc_roc_ovr", "acierto_mas_menos_1"]
    out = {
        "casos_prueba": int(len(y_te)),
        "arquitectura_mlp": f"{Xtr.shape[1]} entradas -> 128 -> 64 -> 5 (ReLU, dropout 0.2)",
        "parametros_mlp": int(sum(p.numel() for p in red.parameters())),
        "epocas_entrenadas": len(curva), "mejor_epoca": int(np.argmin(curva)) + 1,
        "random_forest": {k: rf[k] for k in claves},
        "mlp": {k: mlp[k] for k in claves},
        "mlp_subtriaje": mlp["subtriaje_modelo"],
        "mlp_graves_detectados": mlp["graves_detectados_modelo"],
        "segunda_opinion": consenso,
    }
    (salida / "models" / "metricas_dl.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, required=True)
    print(json.dumps(principal(ap.parse_args().datos), indent=2, ensure_ascii=False))
