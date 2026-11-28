"""Extratores genéricos de séries (catch22 e MiniRocket), como no TS2TabPFN, com cache em disco.

Os dois são não supervisionados: catch22 não aprende nada, e o MiniRocket só aprende os
vieses das convoluções. Para não usar o teste, o MiniRocket é ajustado só nas dobras de treino.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import INTERIM, LEADS


def catch22(X: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    """22 features por derivação (264 colunas)."""
    cache = INTERIM / "catch22.parquet"
    if cache.exists():
        f = pd.read_parquet(cache)
        if np.array_equal(f.index.values, ids):
            return f
    from aeon.transformations.collection.feature_based import Catch22

    t = Catch22(n_jobs=-1)
    t.fit(np.asarray(X[:10], dtype=np.float64))
    F = np.vstack([t.transform(np.asarray(X[i:i + 1000], dtype=np.float64))   # em lotes: 8 GB de RAM
                   for i in range(0, len(X), 1000)])
    nomes = [f"c22_{j}_{ld}" for ld in LEADS for j in range(22)]
    f = pd.DataFrame(F.astype("float32"), index=ids, columns=nomes)
    f.index.name = "ecg_id"
    f.to_parquet(cache)
    return f


def minirocket(X: np.ndarray, ids: np.ndarray, treino: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """MiniRocket multivariado (~10 mil features), ajustado só nos registros de treino."""
    cache = INTERIM / f"minirocket_s{seed}.npy"
    if cache.exists():
        F = np.load(cache)
    else:
        from aeon.transformations.collection.convolution_based import MiniRocket

        t = MiniRocket(random_state=seed, n_jobs=-1)
        t.fit(np.asarray(X[treino], dtype=np.float32))
        F = np.vstack([t.transform(np.asarray(X[i:i + 2000], dtype=np.float32))
                       for i in range(0, len(X), 2000)]).astype("float32")
        np.save(cache, F)
    f = pd.DataFrame(F, index=ids, columns=[f"mr_{j}" for j in range(F.shape[1])])
    f.index.name = "ecg_id"
    return f


def pca_treino(F: pd.DataFrame, treino_ids: np.ndarray, k: int = 120, prefixo: str = "pc") -> pd.DataFrame:
    """Padroniza e projeta em k componentes principais ajustados só nos registros de treino."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(F.loc[treino_ids].values)
    pca = PCA(n_components=k, random_state=0).fit(sc.transform(F.loc[treino_ids].values))
    Z = pca.transform(sc.transform(F.values)).astype("float32")
    out = pd.DataFrame(Z, index=F.index, columns=[f"{prefixo}{j}" for j in range(k)])
    out.attrs["variancia_explicada"] = float(pca.explained_variance_ratio_.sum())
    return out
