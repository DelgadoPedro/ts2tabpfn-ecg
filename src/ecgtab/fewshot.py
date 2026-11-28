"""Estudo few-shot: diagnósticos SCP específicos com poucos exemplos positivos.

Desenho:
- Reservatório de exemplos nas dobras 1–8; teste nas dobras 9 e 10. Ambas foram validadas
  por cardiologista e nada é ajustado, então a dobra 9 pode ser teste. Assim dobram os
  positivos de teste das classes raras.
- Para cada código, k positivos (5, 10, 20, 50) + 500 negativos sorteados do reservatório.
- Os positivos são aninhados: o k=5 está contido no k=10, e assim por diante.
- Os negativos são fixos por repetição, os mesmos para todos os k, modelos e features.
- As comparações são, portanto, pareadas.
"""
from __future__ import annotations

import time
import zlib

import numpy as np
import pandas as pd

from .data import INTERIM, PTBXL

FEW = INTERIM / "fewshot"
KS = [5, 10, 20, 50]
N_NEG = 500

# Códigos cuja definição é, essencialmente, um limiar sobre uma medida que já está entre as
# features clínicas (frequência, PR, QT, voltagens). Para eles, as features clínicas têm
# vantagem "de definição"; os resultados são reportados à parte.
DEFINIDOS_POR_MEDIDA = {"SR", "NORM", "SBRAD", "STACH", "1AVB", "LPR", "LNGQT", "LVOLT", "HVOLT", "VCLVH"}


def rotulos_scp(db: pd.DataFrame) -> pd.DataFrame:
    """Matriz binária ECG × código SCP (presença do código, qualquer verossimilhança)."""
    scp = pd.read_csv(PTBXL / "scp_statements.csv", index_col=0)
    Y = pd.DataFrame(0, index=db.index, columns=scp.index, dtype="int8")
    for ecg, d in db["scp_codes"].items():
        for c in d:
            if c in Y.columns:
                Y.at[ecg, c] = 1
    return Y


def tipo_codigo() -> pd.Series:
    scp = pd.read_csv(PTBXL / "scp_statements.csv", index_col=0)
    return scp.apply(lambda r: "diagnóstico" if r.diagnostic == 1 else "forma" if r.form == 1 else "ritmo", axis=1)


def seleciona_codigos(Y: pd.DataFrame, ids_pool, ids_te, min_te: int = 20, min_pool: int = 60) -> list[str]:
    pos_te, pos_pool = Y.loc[ids_te].sum(), Y.loc[ids_pool].sum()
    return [c for c in Y.columns if pos_te[c] >= min_te and pos_pool[c] >= min_pool]


def contexto(y_pool: pd.Series, k: int, rep: int, codigo: str) -> np.ndarray:
    """k positivos (aninhados em k) + N_NEG negativos (fixos por rep), ids do reservatório."""
    semente = zlib.crc32(f"{codigo}|{rep}".encode())  # determinístico entre máquinas
    rng = np.random.default_rng(semente)
    pos = rng.permutation(y_pool.index[y_pool == 1].values)[:k]
    neg = rng.choice(y_pool.index[y_pool == 0].values, size=N_NEG, replace=False)
    return np.concatenate([pos, neg])


def _modelo(nome: str, seed: int):
    if nome == "tabpfn":
        from .modelos import _tabpfn

        return _tabpfn(seed)
    if nome == "lgbm":
        import lightgbm as lgb

        # Sem ajuste, mas com folhas pequenas permitidas (o padrão de 20 por folha
        # impediria qualquer divisão com 5 positivos).
        return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=3,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1,
                                  random_state=seed, n_jobs=-1)
    if nome == "logreg":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    if nome == "ridgecv":
        # Classificador do ROCKET/MiniRocket (como no aeon): padroniza + RidgeClassifierCV,
        # com alpha escolhido por validação leave-one-out eficiente.
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import RidgeClassifierCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))
    raise ValueError(nome)


def _escore(m, X: np.ndarray) -> np.ndarray:
    """Probabilidade da classe positiva; para o Ridge (sem probabilidade), a função de decisão.
    AUC e AUPRC só dependem da ordem dos escores, então as duas formas são comparáveis."""
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def tag_modelo(nome: str) -> str:
    if nome != "tabpfn":
        return nome
    from .modelos import TABPFN_NEST, TABPFN_VERSAO

    return f"tabpfn-{TABPFN_VERSAO}" + ("" if TABPFN_NEST == 4 else f"-e{TABPFN_NEST}")


def rodar(feats: str, F: pd.DataFrame, Y: pd.DataFrame, codigos: list[str], ids_pool, ids_te,
          modelo: str, k: int, rep: int, lote: int = 1000) -> pd.DataFrame:
    """Probabilidades no teste para todos os códigos, numa configuração (feats, modelo, k, rep). Usa cache."""
    FEW.mkdir(parents=True, exist_ok=True)
    arq = FEW / f"{feats}__{tag_modelo(modelo)}__k{k}__r{rep}.parquet"
    if arq.exists():
        return pd.read_parquet(arq)
    Xte = F.loc[ids_te].values
    out = pd.DataFrame(index=pd.Index(ids_te, name="ecg_id"))
    t0 = time.time()
    for c in codigos:
        ctx = contexto(Y.loc[ids_pool, c], k, rep, c)
        m = _modelo(modelo, rep)
        m.fit(F.loc[ctx].values, Y.loc[ctx, c].values)
        out[c] = np.concatenate([_escore(m, Xte[i:i + lote])
                                 for i in range(0, len(Xte), lote)]).astype("float32")
    out["_segundos"] = time.time() - t0
    out.to_parquet(arq)
    print(f"  {arq.name}: {time.time() - t0:.0f}s", flush=True)
    return out

