# Relatório — Few-shot em diagnósticos de ECG (TabPFN + medidas clínicas)

## Execução

| Item | Valor |
|---|---|
| Ambiente | Kaggle, 2× Tesla T4, em 2026-11-23 |
| Download | 2026-11-23T12:18:48Z, 0 falhas de SHA256 |
| Configurações | 156 de 156 concluídas |
| Modelo | **TabPFN v2**, 8 estimadores. O secret `TABPFN_TOKEN` não foi lido nesta execução, e o notebook caiu para o v2. Para repetir com o TabPFN 2.5 do artigo, rodar de novo com o secret anexado. |
| Resultados | Tabelas em `results/fewshot/`; as previsões brutas não vão para o repositório |

## Pergunta

Se só existem **k exemplos** de um diagnóstico (k = 5, 10, 20, 50), qual combinação de features e classificador aprende melhor?

## Protocolo

- **Diagnósticos:** 48 códigos SCP do PTB-XL com ≥ 20 casos no teste e ≥ 60 no reservatório. São 31 diagnósticos, 11 de forma e 6 de ritmo.
- **Teste:** dobras 9 e 10, com 4.304 ECGs, todos com laudo validado por cardiologista. O reservatório de treino são as dobras 1–8.
- **Contexto de cada ajuste:** k positivos + 500 negativos sorteados, com 3 repetições.
  - Os positivos são aninhados: os 5 estão contidos nos 10, e assim por diante.
  - Os negativos são os mesmos para todos os métodos, então as comparações são pareadas.
- **Features:**
  - medidas clínicas 12SL (núcleo, 121 colunas);
  - medidas clínicas ECGDeli (núcleo, aberto);
  - MiniRocket-PCA (120 colunas);
  - MiniRocket completo (9.996 colunas, só para o ROCKET clássico).
- **Classificadores:**
  - TabPFN;
  - LightGBM (folhas pequenas permitidas);
  - regressão logística;
  - RidgeClassifierCV, o classificador do ROCKET.
- **ROCKET clássico:** MiniRocket completo + RidgeClassifierCV, como no aeon. É a referência da família ROCKET usada no artigo do TS2TabPFN.
- **Métricas:** AUC e AUPRC por código, médias sobre as repetições e depois sobre os códigos.
- **Teste estatístico:** Wilcoxon pareado por código, o mesmo tipo de teste do artigo.
- **Variação entre repetições:** desvio-padrão da AUC média ≤ 0,009 em todas as configurações.

## Resultados

### AUC média nos 48 códigos

| Features + classificador | k = 5 | k = 10 | k = 20 | k = 50 |
|---|---|---|---|---|
| **Clínicas 12SL + TabPFN** | **0,825** | **0,857** | **0,885** | **0,904** |
| Clínicas 12SL + LightGBM | 0,802 | 0,844 | 0,871 | 0,897 |
| Clínicas ECGDeli + TabPFN | 0,789 | 0,828 | 0,862 | 0,887 |
| Clínicas ECGDeli + LightGBM | 0,770 | 0,814 | 0,847 | 0,877 |
| Clínicas 12SL + RidgeCV | 0,784 | 0,814 | 0,840 | 0,865 |
| **ROCKET clássico** (MiniRocket + RidgeCV) | 0,732 | 0,779 | 0,819 | 0,858 |
| MiniRocket-PCA + TabPFN (TS2TabPFN genérico) | 0,725 | 0,776 | 0,818 | 0,858 |
| Clínicas 12SL + regressão logística | 0,765 | 0,794 | 0,825 | 0,856 |
| MiniRocket-PCA + LightGBM | 0,682 | 0,723 | 0,766 | 0,830 |

A **AUPRC** dá a mesma ordem. Clínicas 12SL + TabPFN fica entre 0,263 (k = 5) e 0,371 (k = 50), contra 0,198 e 0,299 do ROCKET clássico. Os valores absolutos são baixos porque as classes são raras (prevalência mediana ≈ 2%).

### Comparações pareadas por código (AUC)

| Comparação | k = 5 | k = 10 | k = 20 | k = 50 |
|---|---|---|---|---|
| **Clínicas + TabPFN vs. ROCKET clássico** | **+0,092** (43/48, p < 10⁻⁴) | +0,078 (45/48) | +0,066 (45/48) | +0,046 (44/48) |
| Clínicas + TabPFN vs. clínicas + LightGBM | +0,023 (40/48, p < 10⁻⁴) | +0,013 (34/48, p < 0,001) | +0,014 (38/48) | +0,007 (38/48) |
| Clínicas + TabPFN vs. clínicas + RidgeCV | +0,041 (42/48) | +0,043 (44/48) | +0,045 (45/48) | +0,040 (46/48) |
| Clínicas + TabPFN vs. clínicas + regressão logística | +0,059 (44/48) | +0,063 (47/48) | +0,061 (47/48) | +0,048 (47/48) |
| Clínicas 12SL vs. MiniRocket-PCA (ambas no TabPFN) | +0,099 (45/48) | +0,081 | +0,067 | +0,046 |
| Clínicas ECGDeli vs. MiniRocket-PCA (ambas no TabPFN) | +0,064 (42/48) | +0,052 | +0,044 | +0,028 |
| TS2TabPFN genérico vs. ROCKET clássico | −0,007 (p = 0,27) | −0,004 (p = 0,60) | −0,002 (p = 0,84) | −0,000 (p = 0,80) |

- Entre parênteses: em quantos códigos A venceu B. Todos os p sem valor explícito são < 0,01.
- **Diagnósticos definidos por limiar de medida** (frequência, PR, QT, voltagens; 9 códigos): retirando-os, o quadro não muda. Nos 39 restantes, clínicas + TabPFN faz 0,822 com k = 5, contra 0,734 do ROCKET clássico.

### Onde as medidas clínicas ganham e perdem (k = 10, clínicas + TabPFN vs. ROCKET clássico)

- **Maiores ganhos:** infartos e onda Q.
  - IMI: +0,24; AMI: +0,22; LMI: +0,14; ASMI: +0,13; QWAVE: +0,16.
  - Também ganham PR longo (LPR, 1AVB: +0,18 a +0,20), sobrecargas (LAO/LAE, RAO/RAE, LVH: +0,10 a +0,12) e isquemias regionais.
  - São exatamente os achados que o laudo lê nas medidas de onda Q, ST e intervalos.
- **Únicas perdas relevantes:** extrassístoles ventriculares (PVC: −0,15) e atriais (PAC: −0,03), além de arritmia sinusal (SARRH: empate perto de 0,52).
  - São eventos de batimentos isolados ou de variação entre batimentos.
  - As medidas clínicas do núcleo vêm do batimento mediano e não carregam a variabilidade RR. O MiniRocket olha os 10 s inteiros.
- **Por tipo de código** (média da diferença):

  | Tipo | Diferença |
  |---|---|
  | Diagnóstico | +0,089 |
  | Forma | +0,070 |
  | Ritmo | +0,037 |

## Conclusões

1. **Clínicas + TabPFN é o melhor método em todos os k,** com margens confiáveis sobre todos os outros.
2. **Eficiência de dados:** com 5 exemplos (0,825), clínicas + TabPFN supera o ROCKET clássico com 20 (0,819). Com 10 (0,857), empata com o ROCKET com 50 (0,858). Isso equivale a precisar de **4 a 5 vezes menos exemplos**.
3. **As features clínicas são o fator dominante.** Ganham de +0,05 a +0,10 sobre as genéricas no TabPFN. O ganho é maior quanto menor o k, e vale também para o ECGDeli, que é aberto.
4. **O TabPFN é o melhor classificador para essas features.**
   - Vence o LightGBM (+0,007 a +0,023, maior com menos exemplos).
   - Vence com folga os modelos lineares (RidgeCV, regressão logística: +0,04 a +0,06).
   - Ao contrário do esperado, os modelos lineares não são bons em few-shot aqui. As medidas clínicas parecem exigir relações não lineares, como limiares e combinações de derivações.
5. **O TS2TabPFN genérico (MiniRocket-PCA + TabPFN) empata com o ROCKET clássico em todos os k.** Isso reproduz, em ECG e em few-shot, a paridade com o estado da arte relatada no artigo para classificação. O ganho real vem de trocar as features genéricas pelas clínicas.
6. **Limitação concreta e acionável:** as medidas do batimento mediano não veem eventos isolados (extrassístoles) nem a variabilidade do ritmo. Acrescentar features de RR/HRV deve fechar essa lacuna.

## Limitações

- **TabPFN v2 em vez do 2.5.** O resultado do artigo usa o 2.5; com ele, os números do TabPFN devem igualar ou melhorar, mas isso precisa ser rodado.
- **Uma divisão** (reservatório 1–8, teste 9–10). A variação vem dos sorteios de exemplos e dos códigos, não de dobras.
- **Códigos com ≥ 20 casos de teste.** Os mais raros do PTB-XL ficaram de fora por falta de casos para avaliar.
- **Medidas comerciais (12SL).** O ECGDeli aberto confirma a direção, mas fica de 0,02 a 0,035 abaixo.
- **Sem ajuste de hiperparâmetros,** exceto o alpha do RidgeCV, que é parte do método ROCKET.

## Próximos passos

1. **Repetir com o TabPFN 2.5,** com o secret anexado. A rodada leva ~9 h no Kaggle.
2. **Acrescentar features de ritmo** (intervalos RR, HRV, contagem de batimentos ectópicos) e ver se PVC, PAC e SARRH melhoram.
3. **Combinar:** clínicas + MiniRocket no TabPFN, para ver se as genéricas compensam só nos códigos de ritmo.
4. **Validação externa** em outra base de 12 derivações (por exemplo, Chapman-Shaoxing ou CPSC 2018 do PhysioNet Challenge).
