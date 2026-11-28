"""Leitura do PTB-XL: metadados, rótulos de superclasse, dobras e sinais a 100 Hz."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PTBXL = RAW / "ptb-xl" / "1.0.3"
PLUS = RAW / "ptb-xl-plus" / "1.0.1" / "features"
SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def metadados() -> pd.DataFrame:
    """Uma linha por ECG (índice ecg_id) com dobra, paciente e rótulos binários de superclasse.

    Segue Strodthoff et al. (2020): um código SCP conta para a superclasse se for diagnóstico,
    qualquer que seja a verossimilhança anotada. Registros sem superclasse são marcados.
    """
    db = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(PTBXL / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]["diagnostic_class"].to_dict()
    sup = db["scp_codes"].apply(lambda d: sorted({diag[c] for c in d if c in diag}))
    for c in SUPER:
        db[c] = sup.apply(lambda s, c=c: int(c in s))
    db["n_super"] = db[SUPER].sum(axis=1)
    return db


def sinais(db: pd.DataFrame) -> np.ndarray:
    """Array (n, 12, 1000) float32 com os sinais a 100 Hz, em mV, na ordem de db. Cacheado."""
    import wfdb

    INTERIM.mkdir(parents=True, exist_ok=True)
    cache = INTERIM / "sinais_100hz.npy"
    ids = INTERIM / "sinais_100hz_ids.npy"
    if cache.exists() and np.array_equal(np.load(ids), db.index.values):
        return np.load(cache, mmap_mode="r")
    X = np.empty((len(db), 12, 1000), dtype=np.float32)
    for i, f in enumerate(db["filename_lr"]):
        sig, meta = wfdb.rdsamp(str(PTBXL / f))
        assert [s.upper() for s in meta["sig_name"]] == [s.upper() for s in LEADS], meta["sig_name"]
        X[i] = sig.T
    np.save(cache, X)
    np.save(ids, db.index.values)
    return X


def features_clinicas(fonte: str = "12sl") -> pd.DataFrame:
    """Tabela de medidas clínicas do PTB-XL+ (12sl, unig ou ecgdeli), índice ecg_id."""
    f = pd.read_csv(PLUS / f"{fonte}_features.csv", index_col="ecg_id")
    return f.apply(pd.to_numeric, errors="coerce").astype("float32")


# Critérios clássicos de laudo: Q patológica (infarto), ST/T (isquemia), QRS/eixo (condução),
# amplitudes R/S (hipertrofia, ex. Sokolow-Lyon), P (átrios) + medidas globais.
MEDIDAS_POR_DERIVACAO = ["P_Amp", "Q_Amp", "Q_Dur", "R_Amp", "S_Amp", "ST_Amp", "ST_Amp18", "T_Amp",
                         "ST_Elev"]  # ST_Elev só existe no ECGDeli (que não tem ST_Amp)


def clinicas_nucleo(f: pd.DataFrame) -> pd.DataFrame:
    """Subconjunto enxuto (~120 colunas): medidas globais + 8 medidas por derivação."""
    glob = [c for c in f.columns if c.endswith("_Global") and not c.endswith(("_iqr", "_count"))]
    por = [f"{m}_{ld}" for m in MEDIDAS_POR_DERIVACAO for ld in LEADS if f"{m}_{ld}" in f.columns]
    return f[glob + por]
