"""AUC macro e bootstrap por paciente (registros do mesmo paciente saem juntos)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import SUPER


def auc_macro(Y: pd.DataFrame, P: pd.DataFrame) -> float:
    return float(np.mean([roc_auc_score(Y[c], P[c]) for c in SUPER]))


def auc_por_classe(Y: pd.DataFrame, P: pd.DataFrame) -> dict:
    return {c: float(roc_auc_score(Y[c], P[c])) for c in SUPER}


def bootstrap_paciente(Y: pd.DataFrame, pac: pd.Series, preds: dict[str, pd.DataFrame],
                       B: int = 1000, seed: int = 0) -> pd.DataFrame:
    """AUC macro de cada modelo em B reamostragens de pacientes do teste (mesmas para todos)."""
    rng = np.random.default_rng(seed)
    grupos = pd.Series(np.arange(len(Y)), index=Y.index).groupby(pac.loc[Y.index].values).apply(np.array)
    gl = list(grupos.values)
    Yv = Y[SUPER].values
    Pv = {k: v.loc[Y.index, SUPER].values for k, v in preds.items()}
    res = []
    for _ in range(B):
        ii = np.concatenate([gl[j] for j in rng.integers(0, len(gl), len(gl))])
        linha = {}
        for k, p in Pv.items():
            linha[k] = np.mean([roc_auc_score(Yv[ii, j], p[ii, j]) for j in range(len(SUPER))])
        res.append(linha)
    return pd.DataFrame(res)


def compara(boot: pd.DataFrame, a: str, b: str) -> dict:
    """Diferença a − b de AUC macro: IC95 e fração de reamostragens com a ≤ b (p unilateral)."""
    d = boot[a] - boot[b]
    return {"dif": float(d.mean()), "ic95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_unilateral": float((d <= 0).mean())}
