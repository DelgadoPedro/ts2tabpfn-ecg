"""Cabeças de classificação (TabPFN e LightGBM), uma tarefa binária por superclasse.

As previsões de cada configuração vão para data/interim/preds/, para rodar aos poucos e
comparar depois sem re-treinar.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from .data import INTERIM, SUPER

PREDS = INTERIM / "preds"
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(INTERIM.parent / "modelos_tabpfn"))
TABPFN_VERSAO = os.environ.get("TABPFN_VERSAO", "v2")  # "v2" (sem login) ou "v2.5" (exige licença)
TABPFN_NEST = int(os.environ.get("TABPFN_NEST", "4"))  # nº de estimadores do ensemble do TabPFN


def _tabpfn(seed: int):
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    v = {"v2": ModelVersion.V2, "v2.5": ModelVersion.V2_5}[TABPFN_VERSAO]
    m = TabPFNClassifier.create_default_for_version(v)
    # 4 estimadores por padrão (o do pacote usa mais): a GTX 1660 de 6 GB era o gargalo
    m.set_params(device="cuda" if torch.cuda.is_available() else "cpu", random_state=seed,
                 ignore_pretraining_limits=True, n_estimators=TABPFN_NEST)
    return m


def _lgbm(seed: int, n_feat: int):
    import lightgbm as lgb

    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                              subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.5 if n_feat < 2000 else 0.1,
                              verbose=-1, random_state=seed, n_jobs=-1)


def contexto(ids_treino: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """Subamostra aleatória (a mesma para todos os conjuntos de features com a mesma seed)."""
    if n is None or n >= len(ids_treino):
        return np.sort(ids_treino)
    return np.sort(np.random.default_rng(seed).choice(ids_treino, size=n, replace=False))


def rodar(nome_feats: str, F: pd.DataFrame, Y: pd.DataFrame, ids_tr: np.ndarray, ids_te: np.ndarray,
          modelo: str, n: int | None, seed: int = 0, lote: int = 1000) -> pd.DataFrame:
    """Treina (ou condiciona, no TabPFN) e devolve probabilidades no teste. Usa cache."""
    PREDS.mkdir(parents=True, exist_ok=True)
    tag = modelo if modelo != "tabpfn" else f"tabpfn-{TABPFN_VERSAO}" + ("" if TABPFN_NEST == 4 else f"-e{TABPFN_NEST}")
    arq = PREDS / f"{nome_feats}__{tag}__n{n or 'all'}__s{seed}.parquet"
    if arq.exists():
        return pd.read_parquet(arq)
    ctx = contexto(ids_tr, n, seed)
    Xtr, Xte = F.loc[ctx].values, F.loc[ids_te].values
    out = pd.DataFrame(index=pd.Index(ids_te, name="ecg_id"))
    t0 = time.time()
    for c in SUPER:
        y = Y.loc[ctx, c].values
        m = _tabpfn(seed) if modelo == "tabpfn" else _lgbm(seed, F.shape[1])
        m.fit(Xtr, y)
        out[c] = np.concatenate([m.predict_proba(Xte[i:i + lote])[:, 1] for i in range(0, len(Xte), lote)])
    out.attrs["segundos"] = time.time() - t0
    out["_segundos"] = time.time() - t0
    out.to_parquet(arq)
    print(f"  {arq.name}: {time.time() - t0:.0f}s", flush=True)
    return out
