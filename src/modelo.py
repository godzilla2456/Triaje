"""Núcleo de estimación del triaje: probabilidad de cada nivel KTAS con datos completos o incompletos.

Flujo (todo en milisegundos, sin red ni LLM):
  1. Si faltan signos vitales, se «completan» con los de los K pacientes de referencia más parecidos en lo que SÍ
     se midió (vecinos más cercanos). Cada completación es un mundo plausible.
  2. Para cada completación se calcula P(nivel) con el Random Forest (y, si la calibración lo justifica, la red
     neuronal), y las reglas clínicas mueven la probabilidad hacia niveles más graves cuando se activan.
  3. Se promedia: P(nivel | lo observado) = marginalización sobre lo que falta.
  4. El nivel se decide por costo esperado (src/decision.py) y se acompaña de un conjunto de niveles plausibles.
  5. Si faltan datos, se calcula cuál medición reduciría más el costo esperado (valor de la información).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import red_neuronal
from .decision import conjunto_plausible, decidir, grupo_faltantes, matriz_costos
from .preprocesamiento import FEATURES, NUMERIC_FEATURES, SIGNOS_VITALES, preparar_lote
from .reglas import NIVEL_SIN_REGLA, VERSION_REGLAS, regla_nivel, regla_nivel_lote

RAIZ = Path(__file__).resolve().parents[1]
DIR_MODELOS = RAIZ / "models"
K_VECINOS = 40
VOI_MINIMO = 0.05          # ganancia mínima (en unidades de costo esperado) para sugerir una medición


@dataclass
class Resultado:
    nivel_modelo: int                    # decisión del modelo (sin reglas) por costo esperado
    confianza: float                     # probabilidad del nivel del sistema
    probabilidades: list[float]          # P(nivel real = KTAS 1..5) del sistema (modelo + reglas)
    nivel_reglas: int                    # 5 = ninguna regla
    motivos_reglas: list[str] = field(default_factory=list)
    nivel_sistema: int = 5               # decisión final por costo esperado (nunca menos grave que lo que exigen las reglas)
    revision_humana: bool = False        # el conjunto plausible abarca más de un nivel (caso incierto)
    ms: float = 0.0
    conjunto: list[int] = field(default_factory=list)       # niveles plausibles (cobertura ≈ 95 %)
    faltantes: list[str] = field(default_factory=list)      # signos vitales no medidos
    voi: list[dict] = field(default_factory=list)           # [{"variable", "ganancia"}] de mayor a menor
    versiones: dict = field(default_factory=dict)           # trazabilidad: versión del modelo, de las reglas y de las variables
    atipico: dict | None = None                             # detector no supervisado: {"atipico","puntuacion","umbral","variables"}; no cambia el nivel


def aplicar_reglas(p: np.ndarray, nivel_regla: np.ndarray) -> np.ndarray:
    """Mueve la probabilidad de los niveles menos graves que el exigido por las reglas hacia ese nivel."""
    p = np.asarray(p, dtype=float)
    r = np.asarray(nivel_regla)
    niveles = np.arange(1, 6)[None, :]
    mover = niveles > r[:, None]
    exceso = (p * mover).sum(1)
    out = np.where(mover, 0.0, p)
    out[np.arange(len(p)), np.clip(r, 1, 5) - 1] += np.where(r < NIVEL_SIN_REGLA, exceso, 0.0)
    out[r >= NIVEL_SIN_REGLA] = p[r >= NIVEL_SIN_REGLA]
    return out


class ModeloTriaje:
    def __init__(self, directorio: Path = DIR_MODELOS, usar_red: bool | None = None, k_vecinos: int = K_VECINOS):
        self.rf = joblib.load(directorio / "modelo_rf.joblib")
        self.rf.n_jobs = 1
        self.scaler = joblib.load(directorio / "scaler.joblib")
        self.mapa = {int(k): v for k, v in json.loads((directorio / "mapa_categorias.json").read_text()).items()}
        self.codigo = {v: k for k, v in self.mapa.items()}
        self.meta = json.loads((directorio / "metadata.json").read_text())
        self.metricas = json.loads((directorio / "metricas.json").read_text())
        self.columnas = self.meta["columnas"]
        ruta_cal = directorio / "calibracion.json"
        self.cal = json.loads(ruta_cal.read_text(encoding="utf-8")) if ruta_cal.exists() else {}
        self.costos = matriz_costos(self.cal.get("peso_subtriaje"))
        quiere_red = self.cal.get("estimador", "rf") == "rf+mlp" if usar_red is None else usar_red
        self.red = red_neuronal.RedNeuronal(directorio) if quiere_red and red_neuronal.disponible(directorio) else None
        self.k = k_vecinos
        self.versiones = {"modelo": f"{self.cal.get('estimador', 'rf')}@{self.meta.get('creado_utc', '?')[:10]}",
                          "reglas": VERSION_REGLAS, "variables": len(self.columnas)}
        ruta_det = directorio / "detector_atipicos.joblib"
        try:
            from .anomalias import DetectorAtipicos, VERSION_DETECTOR
            self.detector = DetectorAtipicos.cargar(ruta_det) if ruta_det.exists() else None
        except Exception:
            self.detector, VERSION_DETECTOR = None, None
        if self.detector is not None:
            self.versiones["detector"] = VERSION_DETECTOR.split()[0]
        self._cargar_referencia(directorio)

    # --- referencia para completar datos faltantes ------------------------------------------------
    def _cargar_referencia(self, directorio: Path) -> None:
        ruta = directorio / "referencia.npz"
        self._ref = None
        if not ruta.exists():
            return
        z = np.load(ruta, allow_pickle=False)
        cols = [str(c) for c in z["columnas"]]
        df = pd.DataFrame(z["valores"], columns=cols)
        df["Chief_complain"] = z["motivo"].astype(str)
        self._ref = df
        self._ref_num = df[["Age", "SBP", "DBP", "HR", "RR", "BT", "Saturation", "NRS_pain"]].to_numpy(float)
        self._ref_sd = self._ref_num.std(0) + 1e-9
        self._ref_cat = {c: df[c].to_numpy() for c in ("Sex", "Injury", "Mental", "Pain", "Chief_complain")}

    _NUM_DIST = ["Age", "SBP", "DBP", "HR", "RR", "BT", "Saturation", "NRS_pain"]
    _PESO_CAT = {"Chief_complain": 4.0, "Mental": 3.0, "Pain": 1.0, "Injury": 0.5, "Sex": 0.25}

    def _vecinos(self, fila: pd.Series, k: int) -> np.ndarray:
        """Índices de los k pacientes de referencia más parecidos en lo observado."""
        x = fila[self._NUM_DIST].to_numpy(float)
        obs = ~np.isnan(x)
        d = (((self._ref_num[:, obs] - x[obs]) / self._ref_sd[obs]) ** 2).sum(1)
        for c, w in self._PESO_CAT.items():
            d = d + w * (self._ref_cat[c] != fila[c])
        return np.argpartition(d, k)[:k]

    def _completar(self, df: pd.DataFrame, k: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
        """Devuelve (filas completas, índice de la fila original de cada una). Sin faltantes: la fila tal cual."""
        k = k or self.k
        idx, donante = [], []
        for i in range(len(df)):
            fila = df.iloc[i]
            if self._ref is None or not fila[SIGNOS_VITALES].isna().any():
                idx.append(i); donante.append(-1)
                continue
            v = self._vecinos(fila, k)
            idx.extend([i] * len(v)); donante.extend(v.tolist())
        idx, donante = np.asarray(idx), np.asarray(donante)
        out = df.iloc[idx].reset_index(drop=True)
        for c in NUMERIC_FEATURES:
            out[c] = out[c].astype(float)
        if self._ref is not None:
            usar = donante >= 0
            for c in SIGNOS_VITALES:
                m = usar & out[c].isna().to_numpy()
                if m.any():
                    out.loc[m, c] = self._ref[c].to_numpy()[donante[m]]
        return out, idx

    # --- preparación -------------------------------------------------------
    def _a_matriz(self, raw: pd.DataFrame) -> pd.DataFrame:
        """raw: DataFrame con FEATURES, Chief_complain como nombre de categoría y sin faltantes."""
        x = raw[self.columnas].copy()
        x["Chief_complain"] = x["Chief_complain"].map(self.codigo)
        x[NUMERIC_FEATURES] = self.scaler.transform(x[NUMERIC_FEATURES].astype(float))
        return x

    def _proba_modelo(self, completas: pd.DataFrame) -> np.ndarray:
        x = self._a_matriz(completas)
        p = self.rf.predict_proba(x)
        if self.red is not None:
            p = (p + self.red.predecir_proba(x)) / 2
        return p

    # --- distribución (lote) ---------------------------------------------------
    def distribucion_lote(self, df: pd.DataFrame) -> dict:
        """P(nivel) marginalizando lo que falta. df: FEATURES con NaN permitido en los signos vitales.

        Devuelve {'p_modelo': (n,5) sin reglas, 'p_sistema': (n,5) con reglas, 'nivel_reglas': (n,), 'n_faltantes': (n,)}.
        """
        df = df[FEATURES].reset_index(drop=True)
        completas, idx = self._completar(df)
        p_mod_i = self._proba_modelo(completas)
        r_i = regla_nivel_lote(completas)
        p_sis_i = aplicar_reglas(p_mod_i, r_i)
        n = len(df)
        cuenta = np.bincount(idx, minlength=n).astype(float)[:, None]
        p_mod = np.zeros((n, 5)); p_sis = np.zeros((n, 5))
        np.add.at(p_mod, idx, p_mod_i); np.add.at(p_sis, idx, p_sis_i)
        return {"p_modelo": p_mod / cuenta, "p_sistema": p_sis / cuenta,
                "nivel_reglas": regla_nivel_lote(df), "n_faltantes": df[SIGNOS_VITALES].isna().sum(axis=1).to_numpy(),
                "_completas": completas, "_idx": idx, "_p_sis_i": p_sis_i}

    def _q(self, n_faltantes: int) -> float | None:
        return (self.cal.get("q") or {}).get(grupo_faltantes(n_faltantes))

    # --- valor de la información --------------------------------------------------------
    def valor_informacion(self, completas: pd.DataFrame, p_sis_i: np.ndarray, faltantes: list[str]) -> list[dict]:
        """Reducción esperada del costo al conocer cada signo vital faltante (análisis preposterior).

        Las completaciones son muestras de lo que podría valer lo que falta; se agrupan por terciles del valor y
        se compara el costo esperado de decidir ahora con el de decidir sabiendo el tercil.
        """
        p = p_sis_i.mean(0)
        ahora = float((p @ self.costos).min())
        res = []
        for v in faltantes:
            x = completas[v].to_numpy(float)
            cortes = np.unique(np.quantile(x, [1 / 3, 2 / 3]))
            grupo = np.searchsorted(cortes, x, side="right")
            despues = 0.0
            for g in np.unique(grupo):
                m = grupo == g
                despues += m.mean() * float((p_sis_i[m].mean(0) @ self.costos).min())
            res.append({"variable": v, "ganancia": max(0.0, ahora - despues)})
        return sorted(res, key=lambda d: -d["ganancia"])

    # --- predicción individual --------------------------------------------
    def evaluar(self, datos: dict) -> Resultado:
        t0 = time.perf_counter()
        fila = pd.DataFrame([datos])[self.columnas]
        d = self.distribucion_lote(fila)
        p_sis, p_mod = d["p_sistema"][0], d["p_modelo"][0]
        n_reg, motivos = regla_nivel(datos)
        nivel_sis = decidir(p_sis, self.costos)
        n_falt = int(d["n_faltantes"][0])
        conj = conjunto_plausible(p_sis, self._q(n_falt), nivel_sis)
        faltantes = [c for c in SIGNOS_VITALES if pd.isna(fila.iloc[0][c])]
        voi = self.valor_informacion(d["_completas"], d["_p_sis_i"], faltantes) if faltantes and self._ref is not None else []
        return Resultado(
            nivel_modelo=decidir(p_mod, self.costos), confianza=float(p_sis[nivel_sis - 1]),
            probabilidades=[float(x) for x in p_sis], nivel_reglas=n_reg, motivos_reglas=motivos,
            nivel_sistema=nivel_sis, revision_humana=len(conj) > 1, ms=(time.perf_counter() - t0) * 1000,
            conjunto=conj, faltantes=faltantes, voi=voi, versiones=dict(self.versiones),
            atipico=self.detector.evaluar(datos) if self.detector is not None else None,
        )

    # --- predicción por lote ----------------------------------------------
    def evaluar_lote(self, df: pd.DataFrame) -> pd.DataFrame:
        """Devuelve df original (preparado) + columnas del sistema. Acepta Chief_complain como texto libre."""
        base = preparar_lote(df, list(self.mapa.values()), self.meta["medianas"])
        d = self.distribucion_lote(base)
        p_sis = d["p_sistema"]
        niveles = decidir(p_sis, self.costos)
        out = base.copy()
        out["nivel_modelo"] = decidir(d["p_modelo"], self.costos)
        out["nivel_reglas"] = d["nivel_reglas"]
        out["nivel_sistema"] = niveles
        out["confianza"] = p_sis[np.arange(len(base)), niveles - 1]
        conj = [conjunto_plausible(p_sis[i], self._q(int(d["n_faltantes"][i])), int(niveles[i])) for i in range(len(base))]
        out["conjunto_min"] = [min(c) for c in conj]
        out["conjunto_max"] = [max(c) for c in conj]
        out["revision_humana"] = [len(c) > 1 for c in conj]
        return out
