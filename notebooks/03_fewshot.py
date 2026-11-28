# %% [markdown]
# # 03 — Few-shot: diagnósticos SCP específicos com poucos exemplos
# Pergunta: com k = 5, 10, 20 ou 50 exemplos positivos, o TabPFN sobre medidas clínicas aprende
# melhor que o LightGBM e a regressão logística, e melhor que o TabPFN sobre MiniRocket?
#
# Reservatório nas dobras 1–8, teste nas dobras 9+10. Códigos com ≥ 20 positivos no teste e
# ≥ 60 no reservatório. Mais detalhes em ecgtab/fewshot.py.
#
# Etapas: rodar | analise
#   FEWSHOT_PARTE="i/n" divide as configurações entre n processos (ex.: uma por GPU).
#   FEWSHOT_REPS (padrão 3) define o número de repetições.

# %%
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from ecgtab.data import INTERIM, clinicas_nucleo, metadados  # noqa: E402
from ecgtab.features import pca_treino  # noqa: E402
from ecgtab.fewshot import (DEFINIDOS_POR_MEDIDA, FEW, KS, rodar, rotulos_scp, seleciona_codigos,  # noqa: E402
                            tag_modelo, tipo_codigo)

TAB = ROOT / "reports" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
ETAPAS = sys.argv[1:] or ["rodar", "analise"]
REPS = int(os.environ.get("FEWSHOT_REPS", "3"))
FEATS = ["clin_12sl_nucleo", "mr_pca", "clin_ecgdeli_nucleo"]
MODELOS = ["tabpfn", "lgbm", "logreg", "ridgecv"]
# ROCKET clássico: MiniRocket completo (9.996 features) + RidgeClassifierCV, como no aeon
EXTRA = [("mr", "ridgecv")]

db = metadados()
db = db[db.n_super > 0]                       # mesmo universo das etapas anteriores (caches de features)
ids_pool = db.index[db.strat_fold <= 8].values
ids_te = db.index[db.strat_fold >= 9].values
Y = rotulos_scp(db)
CODIGOS = seleciona_codigos(Y, ids_pool, ids_te)


def carrega(nome: str) -> pd.DataFrame:
    if nome == "mr":
        F = np.load(INTERIM / "minirocket_s0.npy")
        return pd.DataFrame(F, index=metadados().index).reindex(db.index)
    if nome == "mr_pca":
        cache = INTERIM / "mr_pca120.parquet"
        if not cache.exists():
            F = np.load(INTERIM / "minirocket_s0.npy")
            F = pd.DataFrame(F, index=metadados().index).reindex(db.index)
            pca_treino(F, db.index[db.strat_fold <= 8].values, 120, "mrpc").to_parquet(cache)
        return pd.read_parquet(cache).reindex(db.index)
    fonte = nome.split("_")[1]
    f = clinicas_nucleo(pd.read_parquet(INTERIM / f"clin_{fonte}.parquet").reindex(db.index))
    f = f.loc[:, f.isna().mean() < 0.95]
    return f.loc[:, f.nunique(dropna=True) > 1]


# %% Preparar caches de features (antes de dividir entre processos, para não haver corrida)
if "prep" in ETAPAS:
    for f in FEATS:
        print(f, carrega(f).shape, flush=True)

# %% Rodar
if "rodar" in ETAPAS:
    print(f"{len(CODIGOS)} códigos | reservatório {len(ids_pool)} | teste {len(ids_te)} | reps {REPS}", flush=True)
    configs = [(f, m, k, r) for r in range(REPS) for k in KS for f, m in
               [(f, m) for f in FEATS for m in MODELOS] + EXTRA]
    i, n = map(int, os.environ.get("FEWSHOT_PARTE", "0/1").split("/"))
    configs = configs[i::n]
    cache_F = {}
    for f, m, k, r in configs:
        if f not in cache_F:
            cache_F[f] = carrega(f)
        rodar(f, cache_F[f], Y, CODIGOS, ids_pool, ids_te, m, k, r)

# %% Análise
if "analise" in ETAPAS:
    from scipy.stats import wilcoxon
    from sklearn.metrics import average_precision_score, roc_auc_score

    tipos = tipo_codigo()
    linhas = []
    for arq in sorted(FEW.glob("*.parquet")):
        feats, modelo, k, r = arq.stem.split("__")
        P = pd.read_parquet(arq)
        for c in [c for c in P.columns if c != "_segundos"]:
            y = Y.loc[P.index, c]
            linhas.append({"features": feats, "modelo": modelo, "k": int(k[1:]), "rep": int(r[1:]), "codigo": c,
                           "AUC": roc_auc_score(y, P[c]), "AUPRC": average_precision_score(y, P[c]),
                           "prevalencia": float(y.mean()), "segundos": float(P["_segundos"].iloc[0])})
    R = pd.DataFrame(linhas)
    R["tipo"] = R.codigo.map(tipos)
    R["grupo"] = np.where(R.codigo.isin(DEFINIDOS_POR_MEDIDA), "definido por medida", "morfológico/complexo")
    R.round(5).to_csv(TAB / "03_fewshot_por_codigo.csv", index=False)

    # média sobre repetições → uma linha por (features, modelo, k, código)
    M = R.groupby(["features", "modelo", "k", "codigo", "grupo"], as_index=False)[["AUC", "AUPRC"]].mean()
    pd.set_option("display.width", 250)
    for grupo in [None, "morfológico/complexo"]:
        sub = M if grupo is None else M[M.grupo == grupo]
        titulo = "todos os códigos" if grupo is None else grupo
        print(f"\n=== AUC média ({titulo}, {sub.codigo.nunique()} códigos) ===")
        print(sub.pivot_table(index=["features", "modelo"], columns="k", values="AUC").round(4))
        print(f"=== AUPRC média ({titulo}) ===")
        print(sub.pivot_table(index=["features", "modelo"], columns="k", values="AUPRC").round(4))
    resumo = M.groupby(["grupo", "features", "modelo", "k"])[["AUC", "AUPRC"]].mean().round(4)
    resumo.to_csv(TAB / "03_fewshot_resumo.csv")

    # Comparações pareadas por código (Wilcoxon), como nos diagramas do artigo do TS2TabPFN
    tp = tag_modelo("tabpfn")
    pares = [(("clin_12sl_nucleo", tp), ("clin_12sl_nucleo", "lgbm")),
             (("clin_12sl_nucleo", tp), ("clin_12sl_nucleo", "logreg")),
             (("clin_12sl_nucleo", tp), ("mr_pca", tp)),
             (("clin_ecgdeli_nucleo", tp), ("mr_pca", tp)),
             (("clin_12sl_nucleo", tp), ("clin_ecgdeli_nucleo", tp)),
             (("mr_pca", tp), ("mr_pca", "lgbm")),
             (("clin_12sl_nucleo", tp), ("clin_12sl_nucleo", "ridgecv")),
             (("clin_12sl_nucleo", tp), ("mr", "ridgecv")),        # nosso pipeline vs ROCKET clássico
             (("mr_pca", tp), ("mr", "ridgecv")),                  # TS2TabPFN genérico vs ROCKET clássico
             (("clin_12sl_nucleo", "ridgecv"), ("mr", "ridgecv"))]
    comp = []
    for k in KS:
        for (fa, ma), (fb, mb) in pares:
            a = M[(M.features == fa) & (M.modelo == ma) & (M.k == k)].set_index("codigo")
            b = M[(M.features == fb) & (M.modelo == mb) & (M.k == k)].set_index("codigo")
            cod = a.index.intersection(b.index)
            if len(cod) < 5:
                continue
            for met in ["AUC", "AUPRC"]:
                d = a.loc[cod, met] - b.loc[cod, met]
                p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                comp.append({"k": k, "A": f"{fa}|{ma}", "B": f"{fb}|{mb}", "metrica": met, "n_codigos": len(cod),
                             "dif_media": d.mean(), "vitorias_A": int((d > 0).sum()), "p_wilcoxon": p})
    C = pd.DataFrame(comp, columns=["k", "A", "B", "metrica", "n_codigos", "dif_media", "vitorias_A", "p_wilcoxon"])
    print("\n=== Comparações pareadas por código ===")
    print(C[C.metrica == "AUC"].round(4).to_string(index=False) if len(C) else "(sem pares completos ainda)")
    C.round(5).to_csv(TAB / "03_fewshot_comparacoes.csv", index=False)
    (TAB / "03_fewshot_codigos.json").write_text(json.dumps(
        {"codigos": CODIGOS, "n_teste": int(len(ids_te)), "n_reservatorio": int(len(ids_pool)),
         "positivos_teste": {c: int(Y.loc[ids_te, c].sum()) for c in CODIGOS}}, indent=1))
