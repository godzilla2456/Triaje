"""Red neuronal (MLP) para la SEGUNDA OPINIÓN del sistema. Inferencia solo con NumPy.

Se entrena con `python -m src.entrenar_mlp` (PyTorch) y se exporta a models/mlp_triaje.npz/json.
Entrada: las mismas 14 variables que el Random Forest (numéricas ya normalizadas, categóricas en one-hot).
Arquitectura: entradas -> 128 (ReLU) -> 64 (ReLU) -> 5 (softmax). El dropout solo actúa al entrenar.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DIR_MODELOS = Path(__file__).resolve().parents[1] / "models"


def disponible(directorio: Path = DIR_MODELOS) -> bool:
    return (directorio / "mlp_triaje.npz").exists() and (directorio / "mlp_triaje.json").exists()


class RedNeuronal:
    def __init__(self, directorio: Path = DIR_MODELOS):
        meta = json.loads((directorio / "mlp_triaje.json").read_text(encoding="utf-8"))
        self.numericas: list[str] = meta["numericas"]
        self.categoricas: list[str] = meta["categoricas"]
        self.niveles = {c: np.array(v) for c, v in meta["niveles"].items()}
        npz = np.load(directorio / "mlp_triaje.npz")
        self.w = [(npz[f"w{i}"].astype(np.float64), npz[f"b{i}"].astype(np.float64)) for i in (1, 2, 3)]

    def _entradas(self, x: pd.DataFrame) -> np.ndarray:
        partes = [x[self.numericas].to_numpy(dtype=float)]
        for c in self.categoricas:
            partes.append((x[c].to_numpy()[:, None] == self.niveles[c][None, :]).astype(float))
        return np.hstack(partes)

    def predecir_proba(self, x: pd.DataFrame) -> np.ndarray:
        """x: matriz ya preparada (numéricas normalizadas y Chief_complain como código), igual que el Random Forest."""
        h = self._entradas(x)
        for i, (w, b) in enumerate(self.w):
            h = h @ w + b
            if i < 2:
                h = np.maximum(h, 0.0)
        e = np.exp(h - h.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
