# Relatório de viabilidade — TS2TabPFN com features clínicas de ECG

## Execução

| Item | Valor |
|---|---|
| Ambiente | Kaggle, GPU Tesla T4 (16 GB) |
| Rodadas | 2026-11-22 (grade e curva); 2026-11-22/23 (contexto grande, ~9 h) |
| Download | 2026-11-22T20:23:42Z, 43.608 arquivos, 0 falhas de SHA256 |
| Dados | PTB-XL 1.0.3 (100 Hz) + PTB-XL+ 1.0.1 |
| Modelo | TabPFN 2.5, 8 estimadores (padrão do pacote, como no artigo) |
| Comparação | LightGBM (400 árvores, sem ajuste) |
| Resultados | Tabelas finais (das duas rodadas) em `results/superclasses/` |

## Pergunta

No pipeline do TS2TabPFN (features da série → TabPFN, sem treino), as **medidas clínicas do ECG** funcionam melhor do que os extratores genéricos do artigo (catch22 e MiniRocket)?

## Protocolo

- **Divisão:**
  - contexto/treino nas dobras oficiais 1–8;
  - teste na dobra 10 (2.158 ECGs com superclasse);
  - a divisão é por paciente;
  - a dobra 9 não foi usada, porque nada foi ajustado.
- **Tarefa:** 5 tarefas binárias, uma por superclasse (NORM, MI, STTC, CD, HYP). A métrica é a AUC macro.
- **Conjuntos de features:**
  - `clin_*_nucleo`: medidas globais + 9 medidas por derivação. São cerca de 120 colunas no 12SL, um pouco menos no ECGDeli.
  - `clin_*` completo: 531 a 782 colunas.
  - `mr_pca`: MiniRocket (9.996 features), reduzido a 120 componentes por PCA ajustada só no treino.
  - `c22`: catch22, 264 colunas.
- **Contexto:** para cada tamanho de contexto, todos os conjuntos usam a mesma subamostra. Por isso as comparações são pareadas.
- **Incerteza:**
  - IC95 por bootstrap de pacientes (1.000 reamostragens);
  - p unilateral;
  - curva de aprendizado com 3 sementes de contexto até n = 1.000.

## Resultados

### 1. Features clínicas vs. genéricas (TabPFN 2.5, contexto de 1.000)

| Features | AUC macro | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| clínicas 12SL (núcleo) | **0,914** | 0,934 | 0,921 | 0,922 | 0,897 | 0,897 |
| clínicas 12SL + MiniRocket-PCA | 0,909 | 0,929 | 0,913 | 0,921 | 0,883 | 0,899 |
| clínicas ECGDeli (núcleo) | 0,899 | 0,921 | 0,890 | 0,916 | 0,879 | 0,887 |
| MiniRocket-PCA | 0,873 | 0,912 | 0,820 | 0,915 | 0,838 | 0,881 |
| catch22 | 0,850 | 0,860 | 0,824 | 0,859 | 0,836 | 0,872 |

Diferenças pareadas (IC95 por bootstrap de pacientes):

| Comparação | Diferença | IC95 | p |
|---|---|---|---|
| clínicas vs. MiniRocket | +0,041 | [+0,034; +0,048] | < 0,001 |
| clínicas vs. catch22 | +0,064 | [+0,056; +0,073] | < 0,001 |
| clínicas + MiniRocket vs. só clínicas | −0,005 | [−0,008; −0,002] | — (piora) |
| ECGDeli (aberto) vs. 12SL (comercial) | −0,016 | [−0,021; −0,010] | — (piora) |

O ganho das medidas clínicas aparece principalmente em **MI** (+0,10 contra o MiniRocket) e **CD** (+0,06). Isso faz sentido clinicamente: infarto se vê pela onda Q e pelo ST, e distúrbios de condução pela duração do QRS. Em STTC e HYP, os extratores genéricos chegam mais perto.

### 2. TabPFN vs. LightGBM com o mesmo número de exemplos

AUC macro; quando há 3 sementes, é a média delas.

| n de contexto/treino | TabPFN, clínicas | LGBM, clínicas | TabPFN, MiniRocket-PCA | LGBM, MiniRocket-PCA |
|---|---|---|---|---|
| 250 | **0,888** | 0,879 | **0,835** | 0,792 |
| 500 | **0,902** | 0,891 | **0,859** | 0,834 |
| 1.000 | **0,914** | 0,907 | **0,876** | 0,854 |
| 2.000 | **0,922** | 0,914 | **0,889** | 0,871 |

- Com o mesmo n, o TabPFN ganha sempre.
- Em n = 1.000, a vantagem é de +0,007 nas features clínicas (IC95 [+0,004; +0,010]) e de +0,018 no MiniRocket (IC95 [+0,013; +0,023]).
- A vantagem é maior com menos dados e com features menos informativas.
- O desvio entre sementes é pequeno (≤ 0,005).

### 3. Com todos os dados de treino (17.084 ECGs), só LightGBM

| Features | AUC macro |
|---|---|
| clínicas Uni-G (748 col.) | **0,938** |
| clínicas 12SL (782 col.) | 0,937 |
| clínicas 12SL + MiniRocket completo | 0,934 |
| clínicas 12SL + MiniRocket-PCA | 0,932 |
| clínicas 12SL (núcleo, 121 col.) | 0,931 |
| clínicas ECGDeli (531 col.) | 0,923 |
| MiniRocket completo (9.996 col.) | 0,913 |
| MiniRocket-PCA | 0,896 |
| catch22 | 0,888 |

Referência da literatura no mesmo protocolo: redes profundas sobre o sinal bruto (Strodthoff et al., 2020), em torno de 0,93.

### 4. TabPFN com contexto grande (2ª rodada no Kaggle)

AUC macro, semente 0. O tempo é o total das 5 superclasses na T4.

| Features | Modelo | 2.000 | 4.000 | 8.000 | todos (17.084) | Tempo com todos |
|---|---|---|---|---|---|---|
| clínicas 12SL núcleo (121 col.) | TabPFN 2.5 | 0,922 | 0,927 | 0,931 | **0,934** | 1 h 29 min |
| clínicas 12SL núcleo (121 col.) | LightGBM | 0,914 | 0,918 | 0,927 | 0,931 | 6 s |
| clínicas 12SL completas (782 col.) | TabPFN 2.5 | — | — | — | **0,939** | 5 h 28 min |
| clínicas 12SL completas (782 col.) | LightGBM | — | — | — | 0,937 | 49 s |
| MiniRocket-PCA | TabPFN 2.5 | 0,889 | — | — | 0,909 | 1 h 29 min |
| MiniRocket-PCA | LightGBM | 0,871 | — | — | 0,896 | 13 s |

Diferenças pareadas com todo o treino:

| Comparação | Diferença | IC95 | p |
|---|---|---|---|
| TabPFN vs. LightGBM, clínicas núcleo | +0,004 | [+0,002; +0,006] | < 0,001 |
| TabPFN vs. LightGBM, clínicas completas | +0,002 | [−0,000; +0,004] | 0,055 |
| TabPFN: todos vs. 2.000 de contexto (núcleo) | +0,012 | [+0,009; +0,015] | < 0,001 |
| TabPFN: clínicas núcleo vs. MiniRocket-PCA | +0,025 | [+0,020; +0,031] | < 0,001 |
| TabPFN: clínicas completas vs. núcleo | +0,005 | [+0,002; +0,007] | < 0,001 |

- Com todo o treino como contexto, o TabPFN deixa de perder para o LightGBM: ganha nas 121 colunas do núcleo e empata nas 782.
- O melhor resultado do estudo é o TabPFN 2.5 sobre as 782 medidas do 12SL: **AUC macro 0,939**. Ele empata com o melhor LightGBM (Uni-G, 0,938), e os dois ficam acima das redes profundas publicadas (~0,93).
- O custo é muito maior: 5,5 h numa T4 contra menos de 1 min do LightGBM.

## Conclusões

1. **A hipótese principal se confirma.**
   - No TS2TabPFN, medidas clínicas superam com folga os extratores genéricos do artigo: +0,04 a +0,06 de AUC macro com 1.000 exemplos e +0,025 com todo o treino, sempre com IC longe de zero.
   - Com cerca de 120 medidas interpretáveis e nenhum treino, o pipeline chega a 0,934.
2. **Somar MiniRocket às medidas clínicas não ajuda;** piora um pouco. Para estas classes, as medidas clínicas já capturam a informação útil do sinal.
3. **O TabPFN 2.5 é melhor ou igual ao LightGBM com qualquer quantidade de dados.**
   - A vantagem é grande com poucos exemplos: +0,01 nas clínicas e +0,04 no MiniRocket com 250.
   - Com todo o treino, ela encolhe para +0,004 ou empate.
4. **A desvantagem vista na 1ª rodada vinha só do contexto limitado a 2.000,** e não do modelo. Com o contexto completo, ela desaparece.
5. **Neste problema, um modelo clássico sobre medidas clínicas já é forte.**
   - O LightGBM com todas as medidas chega a 0,937–0,938, quase o mesmo que o TabPFN, por uma fração do custo.
   - O argumento a favor do TabPFN é o regime de poucos dados, não o desempenho máximo.
6. **O algoritmo de extração importa.**
   - O ECGDeli (aberto) fica cerca de 0,015 abaixo do 12SL (comercial), tanto no TabPFN quanto no LightGBM.
   - O Uni-G empata com o 12SL.
   - Resultados reproduzíveis só com ferramentas abertas pagam esse preço.

## Limitações

- **Uma única dobra de teste** (a 10, que é o padrão do benchmark). Os ICs cobrem a variação de pacientes, não a de dobras.
- **Contexto grande com uma semente só.** As rodadas de 4.000 exemplos em diante têm uma única semente. Com até 1.000, o desvio entre sementes foi ≤ 0,005.
- **Custo:** o TabPFN com 17 mil exemplos e 782 colunas levou 5,5 h numa T4. Isso pesa para validação cruzada completa ou para tarefas com mais classes.
- **Viés dos laudos:** o 12SL e o Uni-G são algoritmos comerciais de interpretação, e parte dos laudos do PTB-XL nasceu automática (31% no total). Na dobra 10, porém:
  - todos os laudos foram validados por cardiologista;
  - só 180 dos 2.158 tiveram laudo inicial automático;
  - reavaliando só nos 1.978 de laudo manual, a AUC muda no máximo 0,003 em todas as configurações das duas rodadas (`02_subconjunto_laudo_manual.csv`).

  Esse viés não explica os resultados.
- **Sem ajuste de hiperparâmetros em nenhum dos modelos.** Um LightGBM ajustado poderia ganhar alguns milésimos e virar o empate.
- **Só as 5 superclasses.** Não foram testadas as 23 subclasses nem os 71 códigos SCP.

## Próximos passos sugeridos

1. ~~TabPFN com contexto completo~~: feito (seção 4).
2. ~~Checagem de viés dos rótulos~~: feita (ver Limitações). Não houve efeito.
3. **Rodar nas outras dobras** (validação cruzada nas 10) para ter variação entre dobras. Com o contexto completo, o custo é de ~1,5 h por dobra no núcleo de 121 colunas.
4. **Tarefas mais finas:** subclasses diagnósticas e códigos SCP. Lá há menos exemplos por classe, justamente o regime em que o TabPFN mais ganha.
5. **Versão totalmente aberta:** melhorar o conjunto do ECGDeli, por exemplo usando todas as colunas, para reduzir a distância para o 12SL.
6. **Interpretabilidade:** medir quais medidas clínicas mais pesam em cada superclasse e conferir se batem com os critérios de laudo (onda Q em MI, QRS em CD, Sokolow-Lyon em HYP).
