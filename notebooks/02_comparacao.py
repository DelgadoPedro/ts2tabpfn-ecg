# %% [markdown]
# # 02 — Features clínicas vs genéricas, TabPFN vs LightGBM
# Protocolo do benchmark PTB-XL (Strodthoff et al., 2020): contexto/treino nas dobras 1–8,
# teste na dobra 10 (dobra 9 não usada, porque nada é ajustado). Uma tarefa binária por
# superclasse; métrica = AUC macro das 5. Mesma subamostra de contexto para todos os
# conjuntos de features (comparação pareada). IC por bootstrap de pacientes.
#
# Etapas (argumento na linha de comando): grade | curva | analise

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from ecgtab.avaliacao import auc_macro, auc_por_classe, bootstrap_paciente, compara  # noqa: E402
from ecgtab.data import INTERIM, SUPER, clinicas_nucleo, metadados  # noqa: E402
from ecgtab.features import pca_treino  # noqa: E402
from ecgtab.modelos import PREDS, TABPFN_NEST, TABPFN_VERSAO, rodar  # noqa: E402

TAB = ROOT / "reports" / "tables"
ETAPAS = sys.argv[1:] or ["grade", "curva", "analise"]
db = metadados()
db = db[db.n_super > 0]
ids_tr = db.index[db.strat_fold <= 8].values
ids_te = db.index[db.strat_fold == 10].values
Y = db[SUPER]


def carrega(nome: str) -> pd.DataFrame:
    """Conjuntos de features, todos reindexados para db (ECGs com superclasse)."""
    if "+" in nome:
        return pd.concat([carrega(p) for p in nome.split("+")], axis=1)
    if nome in ("mr", "mr_pca"):
        F = np.load(INTERIM / "minirocket_s0.npy")
        F = pd.DataFrame(F, index=metadados().index, columns=[f"mr_{j}" for j in range(F.shape[1])])
        F = F.reindex(db.index)
        if nome == "mr_pca":
            cache = INTERIM / "mr_pca120.parquet"
            if not cache.exists():
                Z = pca_treino(F, ids_tr, 120, "mrpc")
                print("MiniRocket PCA: variância explicada", round(Z.attrs["variancia_explicada"], 3))
                Z.to_parquet(cache)
            return pd.read_parquet(cache)
        return F
    if nome == "c22":
        return pd.read_parquet(INTERIM / "catch22.parquet").reindex(db.index)
    fonte = nome.split("_")[1]                                   # clin_12sl, clin_12sl_nucleo, ...
    f = pd.read_parquet(INTERIM / f"clin_{fonte}.parquet").reindex(db.index)
    if nome.endswith("_nucleo"):
        f = clinicas_nucleo(f)
    f = f.loc[:, f.isna().mean() < 0.95]                         # remove colunas quase vazias
    return f.loc[:, f.nunique(dropna=True) > 1]                  # e constantes


# Na GTX 1660 o TabPFN leva ~1 min por superclasse com 1000 de contexto e ~120 features;
# por isso o TabPFN só recebe conjuntos de ~120-260 features e contexto de até 2000.
TABPFN_GRADE = [("clin_12sl_nucleo", 1000), ("clin_ecgdeli_nucleo", 1000), ("mr_pca", 1000), ("c22", 1000),
                ("clin_12sl_nucleo+mr_pca", 1000),
                ("clin_12sl_nucleo", 2000), ("mr_pca", 2000), ("clin_12sl_nucleo+mr_pca", 2000)]
LGBM_SO = ["clin_12sl", "clin_unig", "clin_ecgdeli", "mr", "clin_12sl+mr"]   # conjuntos grandes, só LightGBM

# %% Grade principal
if "grade" in ETAPAS:
    for nome, n in TABPFN_GRADE:
        F = carrega(nome)
        print(nome, F.shape, flush=True)
        rodar(nome, F, Y, ids_tr, ids_te, "lgbm", n)
        rodar(nome, F, Y, ids_tr, ids_te, "lgbm", None)
        rodar(nome, F, Y, ids_tr, ids_te, "tabpfn", n)
    for nome in LGBM_SO:
        F = carrega(nome)
        print(nome, F.shape, flush=True)
        rodar(nome, F, Y, ids_tr, ids_te, "lgbm", None)

# %% Curva de aprendizado: com pouco contexto o TabPFN deveria se destacar
NS = [250, 500, 1000, 2000]
if "curva" in ETAPAS:
    for nome in ["clin_12sl_nucleo", "mr_pca"]:
        F = carrega(nome)
        for n in NS:
            for s in ([0, 1, 2] if n <= 1000 else [0]):
                rodar(nome, F, Y, ids_tr, ids_te, "lgbm", n, seed=s)
                rodar(nome, F, Y, ids_tr, ids_te, "tabpfn", n, seed=s)

# %% Contexto grande: o TabPFN com (quase) todo o treino, para comparar com o LightGBM em pé de igualdade.
# Em ordem crescente de custo; se faltar memória numa configuração, registra e segue para a próxima.
COMPLETO = [("clin_12sl_nucleo", 4000), ("clin_12sl_nucleo", 8000), ("clin_12sl_nucleo", None),
            ("mr_pca", None), ("clin_12sl", None)]
if "completo" in ETAPAS:
    import torch

    for nome, n in COMPLETO:
        F = carrega(nome)
        print(nome, F.shape, "contexto", n or len(ids_tr), flush=True)
        rodar(nome, F, Y, ids_tr, ids_te, "lgbm", n)
        try:
            rodar(nome, F, Y, ids_tr, ids_te, "tabpfn", n, lote=500)
        except Exception as e:  # noqa: BLE001
            if "OutOfMemory" not in type(e).__name__ and "out of memory" not in str(e):
                raise
            print(f"  SEM MEMÓRIA na GPU: {nome} n={n} ({type(e).__name__}); pulando", flush=True)
            torch.cuda.empty_cache()

# %% Análise
if "analise" in ETAPAS:
    linhas, preds = [], {}
    for arq in sorted(PREDS.glob("*.parquet")):
        feats, modelo, n, s = arq.stem.split("__")
        P = pd.read_parquet(arq)
        Yt = Y.loc[P.index]
        linhas.append({"features": feats, "modelo": modelo, "n_contexto": n[1:], "seed": int(s[1:]),
                       "AUC_macro": auc_macro(Yt, P), **auc_por_classe(Yt, P),
                       "segundos": float(P["_segundos"].iloc[0])})
        if s == "s0":
            preds[f"{feats}|{modelo}|{n[1:]}"] = P
    R = pd.DataFrame(linhas)
    R.round(4).to_csv(TAB / "02_resultados.csv", index=False)
    pd.set_option("display.width", 250)
    print(R[R.seed == 0].sort_values("AUC_macro", ascending=False).round(4).to_string(index=False))
    curva = R.groupby(["features", "modelo", "n_contexto"]).AUC_macro.agg(["mean", "std", "count"])
    print(curva.round(4))

    tp = f"tabpfn-{TABPFN_VERSAO}" + ("" if TABPFN_NEST == 4 else f"-e{TABPFN_NEST}")
    pares = [
        (f"clin_12sl_nucleo|{tp}|1000", "clin_12sl_nucleo|lgbm|1000"),       # TabPFN vs LGBM, mesmas features
        (f"mr_pca|{tp}|1000", "mr_pca|lgbm|1000"),
        (f"clin_12sl_nucleo|{tp}|1000", f"mr_pca|{tp}|1000"),               # clínicas vs MiniRocket no TabPFN
        (f"clin_12sl_nucleo|{tp}|1000", f"c22|{tp}|1000"),                  # clínicas vs catch22 no TabPFN
        (f"clin_12sl_nucleo+mr_pca|{tp}|1000", f"mr_pca|{tp}|1000"),        # clínicas somam ao MiniRocket?
        (f"clin_12sl_nucleo+mr_pca|{tp}|1000", f"clin_12sl_nucleo|{tp}|1000"),
        (f"clin_ecgdeli_nucleo|{tp}|1000", f"clin_12sl_nucleo|{tp}|1000"),  # algoritmo aberto vs comercial
        (f"clin_12sl_nucleo+mr_pca|{tp}|2000", "clin_12sl_nucleo+mr_pca|lgbm|all"),  # TabPFN 2k vs LGBM 17k
        (f"clin_12sl_nucleo+mr_pca|{tp}|2000", "clin_12sl+mr|lgbm|all"),
        ("clin_12sl+mr|lgbm|all", "mr|lgbm|all"),
        ("clin_12sl+mr|lgbm|all", "clin_12sl|lgbm|all"),
        # contexto completo: TabPFN vs LightGBM com os mesmos 17 mil exemplos
        (f"clin_12sl_nucleo|{tp}|all", "clin_12sl_nucleo|lgbm|all"),
        (f"clin_12sl_nucleo|{tp}|all", f"clin_12sl_nucleo|{tp}|2000"),
        (f"clin_12sl_nucleo|{tp}|all", f"mr_pca|{tp}|all"),
        (f"clin_12sl|{tp}|all", "clin_12sl|lgbm|all"),
        (f"clin_12sl|{tp}|all", f"clin_12sl_nucleo|{tp}|all"),
    ]
    usados = sorted({k for p in pares for k in p if k in preds})
    boot = bootstrap_paciente(Y.loc[ids_te], db.patient_id, {k: preds[k] for k in usados}, B=1000)
    comp = {f"{a}  vs  {b}": compara(boot, a, b) for a, b in pares if a in preds and b in preds}
    for k, v in comp.items():
        print(f"{k:60s} dif={v['dif']:+.4f} IC95=[{v['ic95'][0]:+.4f}, {v['ic95'][1]:+.4f}] p={v['p_unilateral']:.3f}")
    (TAB / "02_comparacoes.json").write_text(json.dumps(comp, indent=1))

    # Viés de rótulo: toda a dobra 10 foi validada por humano, mas parte dos laudos nasceu automática.
    # Reavalia só nos ECGs cujo laudo inicial foi escrito por um cardiologista.
    manual = db.loc[ids_te].index[~db.loc[ids_te, "initial_autogenerated_report"].astype(bool)]
    sub = {k: {"AUC_todos": auc_macro(Y.loc[P.index], P), "AUC_laudo_manual": auc_macro(Y.loc[manual], P.loc[manual])}
           for k, P in preds.items()}
    sub = pd.DataFrame(sub).T.sort_values("AUC_todos", ascending=False)
    sub["dif"] = sub.AUC_laudo_manual - sub.AUC_todos
    print(f"\nLaudo inicial manual: {len(manual)} de {len(ids_te)} ECGs de teste")
    print(sub.round(4).to_string())
    sub.round(4).to_csv(TAB / "02_subconjunto_laudo_manual.csv")
