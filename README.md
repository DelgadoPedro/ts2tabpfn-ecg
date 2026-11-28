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

## Dados utilizados

| Base | Uso | Licença |
|---|---|---|
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | sinais de 12 derivações a 100 Hz, laudos, dobras | CC BY 4.0 |
| [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/) | medidas clínicas de 3 algoritmos (GE 12SL, Uni-G, ECGDeli) | CC BY 4.0 |

## Autores

Artur de Vlieger Lima, Beatriz Lomes da Silva, Matheus Augusto Silva dos Santos e Pedro Augusto Monteiro Delgado.
