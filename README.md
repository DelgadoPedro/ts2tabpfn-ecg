# Medidas clínicas no lugar de features genéricas: TS2TabPFN para ECG com poucos exemplos

Trabalho prático da disciplina de Aprendizado de Máquina para Séries Temporais (ICMC-USP).

O [TS2TabPFN](https://arxiv.org/abs/2608.04174) classifica séries temporais em duas etapas: extrai
*features* genéricas (catch22, tsfresh, MultiROCKET) e entrega a tabela ao TabPFN, um modelo tabular
pré-treinado que classifica por aprendizado em contexto. Aqui trocamos o extrator genérico por
**medidas clínicas do ECG** (ondas P/Q/R/S/T, ST, intervalos PR e QT, QRS, eixo), vindas do PTB-XL+,
e avaliamos o efeito na classificação de ECG, sobretudo com **poucos exemplos por diagnóstico**.

## Principais resultados

| Experimento | Resultado |
|---|---|
| 5 superclasses, 1.000 exemplos (TabPFN 2.5) | Clínicas 12SL: **0,914** de AUC macro; MiniRocket-PCA: 0,873; catch22: 0,850 |
| 5 superclasses, treino completo (17.084 ECGs) | TabPFN 2.5 + 12SL completo: **0,939**; LightGBM com as mesmas medidas: 0,937 |
| Few-shot, 48 códigos SCP (TabPFN v2) | Com k = 5 positivos: clínicas + TabPFN **0,825** vs. ROCKET clássico 0,732. Iguala o ROCKET com 4 a 5 vezes menos exemplos positivos |

Detalhes em [`reports/relatorio_final_ecg.md`](reports/relatorio_final_ecg.md).

## Estrutura

```
src/ecgtab/            biblioteca do projeto
  download.py          download do PTB-XL (100 Hz) e do PTB-XL+, com conferência de SHA256
  data.py              metadados, rótulos, dobras, sinais e tabelas de medidas clínicas
  features.py          catch22, MiniRocket e PCA (ajustados só no treino)
  modelos.py           TabPFN e LightGBM, com cache de previsões
  fewshot.py           seleção de códigos, amostragem k-shot e classificadores do few-shot
  avaliacao.py         AUC macro e bootstrap por paciente
notebooks/             scripts dos experimentos, em ordem
  01_dados_e_features.py
  02_comparacao.py     Exp. 1 e 2: superclasses (etapas: grade | curva | analise)
  03_fewshot.py        Exp. 3: few-shot em 48 códigos SCP
kaggle/                notebooks e guia para rodar tudo numa GPU do Kaggle
results/               tabelas finais usadas no relatório
  superclasses/        Exp. 1 e 2
  fewshot/             Exp. 3 (AUC e AUPRC por código, comparações pareadas)
reports/               relatórios (final, viabilidade e few-shot)
```

## Dados

| Base | Uso | Licença |
|---|---|---|
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | sinais de 12 derivações a 100 Hz, laudos, dobras | CC BY 4.0 |
| [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/) | medidas clínicas de 3 algoritmos (GE 12SL, Uni-G, ECGDeli) | CC BY 4.0 |

Os dados não estão no repositório. O código os baixa da PhysioNet, confere o SHA256 publicado e
grava um manifesto com a data do download.

## Como reproduzir

Localmente (GPU recomendada para o TabPFN):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
cd src && python -m ecgtab.download && cd ..
python notebooks/01_dados_e_features.py
python notebooks/02_comparacao.py grade curva analise
python notebooks/03_fewshot.py
```

No Kaggle (como foram feitas as rodadas do relatório): siga [`kaggle/GUIA_KAGGLE.md`](kaggle/GUIA_KAGGLE.md).

**Versão do TabPFN:** o TabPFN 2.5 exige conta na Prior Labs e aceite da licença. Defina
`TABPFN_VERSAO=v2.5` e o token em `TABPFN_TOKEN`; sem isso, o código usa o TabPFN v2.
Os experimentos 1 e 2 usaram o 2.5; o experimento 3, o v2.

## Autores

Artur de Vlieger Lima, Beatriz Lomes da Silva, Matheus Augusto Silva dos Santos e Pedro Augusto Monteiro Delgado.

## Licença

Código sob a licença MIT (veja [`LICENSE`](LICENSE)). Os dados seguem as licenças da PhysioNet.
