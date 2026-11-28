"""Download paralelo do PTB-XL (só 100 Hz) e das tabelas de features do PTB-XL+.

Usa o espelho público da PhysioNet no S3 (physionet-open), sem conta. Cada conexão é lenta
(~0,45 MB/s), então baixa muitos arquivos ao mesmo tempo e divide os arquivos grandes em
pedaços com cabeçalho Range. Confere tudo contra o SHA256SUMS.txt publicado e grava um
manifesto com a data do download e o ETag de cada arquivo.

Uso:  cd ecg/src && python -m ecgtab.download
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
S3 = "https://physionet-open.s3.amazonaws.com"
PTBXL = "ptb-xl/1.0.3"
PLUS = "ptb-xl-plus/1.0.1"
CHUNK = 8 * 1024 * 1024


def _get(url: str, rng: tuple[int, int] | None = None) -> tuple[bytes, dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "ecgtab-download"})
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    for tent in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), dict(r.headers)
        except Exception:  # noqa: BLE001
            if tent == 4:
                raise
    raise RuntimeError(url)


def _head(url: str) -> dict:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ecgtab-download"})
    for tent in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return dict(r.headers)
        except Exception:  # noqa: BLE001
            if tent == 4:
                raise
    raise RuntimeError(url)


def baixar(rel: str, destino: Path, pool: ThreadPoolExecutor | None = None) -> dict:
    """Baixa S3/<rel> para destino; arquivos grandes em pedaços paralelos."""
    url = f"{S3}/{rel}"
    h = _head(url)
    tam, etag = int(h["Content-Length"]), h.get("ETag", "").strip('"')
    if destino.exists() and destino.stat().st_size == tam:
        return {"etag": etag, "bytes": tam, "pulado": True}
    destino.parent.mkdir(parents=True, exist_ok=True)
    if tam > 2 * CHUNK and pool is not None:
        partes = [(i, min(i + CHUNK, tam) - 1) for i in range(0, tam, CHUNK)]
        bufs = list(pool.map(lambda r: _get(url, r)[0], partes))
        dados = b"".join(bufs)
    else:
        dados = _get(url)[0]
    assert len(dados) == tam, (rel, len(dados), tam)
    destino.write_bytes(dados)
    return {"etag": etag, "bytes": tam, "pulado": False}


def main(n_threads: int = 24) -> None:
    man_path = RAW / "_manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"arquivos": {}}
    agora = datetime.now(timezone.utc).isoformat(timespec="seconds")

    pequenos = [f"{PTBXL}/{f}" for f in ["ptbxl_database.csv", "scp_statements.csv", "SHA256SUMS.txt", "LICENSE.txt"]]
    pequenos += [f"{PLUS}/{f}" for f in ["SHA256SUMS.txt", "LICENSE.txt", "features/feature_description.csv"]]
    grandes = [f"{PLUS}/features/{f}" for f in ["12sl_features.csv", "unig_features.csv", "ecgdeli_features.csv"]]

    with ThreadPoolExecutor(n_threads) as pool:
        for rel in pequenos + grandes:
            man["arquivos"][rel] = baixar(rel, RAW / rel, pool) | {"baixado_em": agora}
            print("ok", rel, flush=True)

        db = pd.read_csv(RAW / PTBXL / "ptbxl_database.csv")
        regs = [f"{PTBXL}/{f}{ext}" for f in db["filename_lr"] for ext in (".hea", ".dat")]
        futs = {pool.submit(baixar, rel, RAW / rel): rel for rel in regs}
        for k, fut in enumerate(as_completed(futs), 1):
            man["arquivos"][futs[fut]] = fut.result() | {"baixado_em": agora}
            if k % 2000 == 0:
                print(f"registros {k}/{len(regs)}", flush=True)

    # integridade contra o SHA256SUMS publicado
    ruins = []
    for base in (PTBXL, PLUS):
        for linha in (RAW / base / "SHA256SUMS.txt").read_text().splitlines():
            sha, nome = linha.split(maxsplit=1)
            rel = f"{base}/{nome}"
            if rel in man["arquivos"]:
                if hashlib.sha256((RAW / rel).read_bytes()).hexdigest() != sha:
                    ruins.append(rel)
    man["ultimo_download"] = agora
    man["sha256_falhas"] = ruins
    man_path.write_text(json.dumps(man, indent=1))
    print("arquivos:", len(man["arquivos"]), "falhas de SHA256:", ruins)
    sys.exit(1 if ruins else 0)


if __name__ == "__main__":
    main()
