# Medidas clínicas no lugar de features genéricas: TS2TabPFN para classificação de ECG com poucos exemplos

*Trabalho prático — Aprendizado de Máquina para Séries Temporais (ICMC-USP). Rascunho de artigo.*

## 1. Problema

O **TS2TabPFN** classifica séries temporais em duas etapas:
1. extrai features genéricas da série (catch22, tsfresh ou MultiROCKET);
2. entrega a tabela ao **TabPFN**, um modelo tabular pré-treinado que classifica por *in-context learning*, sem treino.

As features genéricas, porém, ignoram o conhecimento do domínio. No ECG, existe um conjunto consolidado de medidas usadas no laudo médico: amplitudes das ondas P, Q, R, S e T, desnível do ST, intervalos PR e QT, duração do QRS e eixo elétrico.

**Perguntas:**
1. Trocar o extrator genérico por **medidas clínicas** melhora o TS2TabPFN em ECG?
2. O TabPFN é o melhor classificador para essas medidas?
3. A vantagem aparece quando há **poucos exemplos** de um diagnóstico, o caso comum das doenças raras?

## 2. Trabalhos relacionados

- **TS2TabPFN** (Merlin & Silva, arXiv 2608.04174): features genéricas + TabPFN 2.5. Empata com o HIVE-COTE 2 em classificação (UCR/UEA) e lidera em regressão extrínseca, sendo bem mais rápido.
- **TabPFN** (Hollmann et al.): *transformer* pré-treinado em dados tabulares sintéticos. Prevê condicionando em exemplos de contexto.
- **ROCKET / MiniRocket / MultiROCKET** (Dempster et al.; Tan et al.): convoluções aleatórias + classificador linear RidgeClassifierCV. São referência em classificação de séries temporais.
- **catch22** (Lubba et al., 2019): 22 estatísticas canônicas de séries temporais.
- **PTB-XL** (Wagner et al., 2020) e seu benchmark (Strodthoff et al., 2021): redes profundas sobre o sinal bruto chegam a AUC macro ≈ 0,93 nas 5 superclasses.
- **PTB-XL+** (Strodthoff et al., 2023): medidas clínicas de três algoritmos para todos os ECGs do PTB-XL.
- **Trabalhos próximos:** já houve TabPFN com 12 medidas de ECG para detectar fibrilação atrial (base hospitalar chinesa, 2026), e few-shot no PTB-XL com redes e *metric learning*. **Não encontramos** TabPFN com medidas clínicas para diagnósticos raros com poucos exemplos.

## 3. Dados

| Item | Detalhe |
|---|---|
| Base | PTB-XL 1.0.3: 21.799 ECGs de 12 derivações, 10 s, 100 Hz, 18.869 pacientes |
| Rótulos | 71 códigos SCP, agrupados em 5 superclasses (Normal, Infarto, ST/T, Condução, Hipertrofia) |
| Medidas clínicas | PTB-XL+ 1.0.1, em três fontes: **12SL** (GE, comercial, 782 col.), **Uni-G** (Glasgow, comercial, 748 col.), **ECGDeli** (aberto, 531 col.) |
| Divisão | Dobras oficiais, separadas por paciente |
| Integridade | Download conferido por SHA256 contra os hashes publicados, 0 falhas. Data registrada no manifesto. |

## 4. Algoritmos comparados

**Extratores de features:**

| Nome | O que é | Colunas |
|---|---|---|
| Clínicas, núcleo | Medidas globais + amplitudes P/Q/R/S/T e ST nas 12 derivações | ~120 |
| Clínicas, completas | Todas as medidas da fonte | 531–782 |
| catch22 | 22 estatísticas × 12 derivações | 264 |
| MiniRocket | Convoluções aleatórias | 9.996 |
| MiniRocket-PCA | MiniRocket reduzido por PCA ajustada só no treino | 120 |

**Classificadores:**
- TabPFN (2.5 nos experimentos 1 e 2; v2 no 3);
- LightGBM;
- regressão logística;
- RidgeClassifierCV.

**ROCKET clássico:** MiniRocket completo + RidgeClassifierCV.

Nenhum modelo teve ajuste de hiperparâmetros, exceto o *alpha* do RidgeCV, que é parte do próprio ROCKET.

## 5. Metodologia

| | Exp. 1: comparação base | Exp. 2: contexto completo | Exp. 3: few-shot |
|---|---|---|---|
| Tarefa | 5 superclasses (uma tarefa binária por classe) | Idem | 48 códigos SCP com ≥ 20 casos de teste |
| Treino / contexto | Dobras 1–8, subamostra de 250 a 2.000 ECGs | Dobras 1–8, de 4.000 até 17.084 ECGs | k = 5, 10, 20, 50 positivos + 500 negativos, das dobras 1–8 |
| Teste | Dobra 10 (2.158 ECGs) | Dobra 10 | Dobras 9 e 10 (4.304 ECGs) |
| Repetições | 3 sorteios de contexto (n ≤ 1.000) | 1 | 3 sorteios |
| Métrica | AUC macro | AUC macro | AUC e AUPRC por código |
| Estatística | Bootstrap de pacientes (IC95, B = 1.000) | Idem | Wilcoxon pareado por código |

- **Comparações pareadas:** todos os métodos usam a mesma amostra de contexto.
- **Infraestrutura:** Kaggle com GPU Tesla T4. A GPU local, de 6 GB, era insuficiente.

## 6. Resultados

### Exp. 1 e 2: cinco superclasses

**Features (TabPFN 2.5, 1.000 exemplos):**

| Features | AUC macro | vs. clínicas 12SL |
|---|---|---|
| **Clínicas 12SL (núcleo)** | **0,914** | — |
| Clínicas 12SL + MiniRocket-PCA | 0,909 | −0,005 (IC95 −0,008 a −0,002) |
| Clínicas ECGDeli (núcleo) | 0,899 | −0,016 (IC95 −0,021 a −0,010) |
| MiniRocket-PCA | 0,873 | −0,041 (IC95 −0,048 a −0,034) |
| catch22 | 0,850 | −0,064 (IC95 −0,073 a −0,056) |

**Quantidade de dados (clínicas 12SL núcleo, AUC macro):**

| Exemplos de contexto | 250 | 1.000 | 2.000 | 8.000 | 17.084 (todos) |
|---|---|---|---|---|---|
| TabPFN 2.5 | **0,888** | **0,914** | **0,922** | **0,931** | **0,934** |
| LightGBM | 0,879 | 0,907 | 0,914 | 0,927 | 0,931 |

**Melhores resultados com todo o treino:**

| Configuração | AUC macro |
|---|---|
| TabPFN 2.5 + clínicas 12SL completas | **0,939** (5,5 h na T4) |
| LightGBM + clínicas Uni-G completas | 0,938 (58 s) |
| LightGBM + clínicas 12SL completas | 0,937 (49 s) |
| *Redes profundas no PTB-XL (literatura)* | *≈ 0,93* |

- Com todo o treino, o TabPFN vence o LightGBM no núcleo (+0,004, IC95 +0,002 a +0,006) e empata nas medidas completas (+0,002, IC95 −0,000 a +0,004).
- **Checagem de viés:** avaliando só os ECGs com laudo escrito por cardiologista desde o início, a AUC muda no máximo 0,003.

### Exp. 3: few-shot em 48 diagnósticos

**AUC média por número de exemplos positivos (k):**

| Método | k = 5 | k = 10 | k = 20 | k = 50 |
|---|---|---|---|---|
| **Clínicas 12SL + TabPFN** | **0,825** | **0,857** | **0,885** | **0,904** |
| Clínicas 12SL + LightGBM | 0,802 | 0,844 | 0,871 | 0,897 |
| Clínicas ECGDeli + TabPFN | 0,789 | 0,828 | 0,862 | 0,887 |
| Clínicas 12SL + RidgeCV | 0,784 | 0,814 | 0,840 | 0,865 |
| ROCKET clássico | 0,732 | 0,779 | 0,819 | 0,858 |
| TS2TabPFN genérico (MiniRocket-PCA + TabPFN) | 0,725 | 0,776 | 0,818 | 0,858 |

**Comparações pareadas por código** (diferença média de AUC; entre parênteses, em quantos dos 48 códigos A venceu B):

| A vs. B | k = 5 | k = 50 |
|---|---|---|
| Clínicas + TabPFN vs. ROCKET clássico | **+0,092** (43/48, p < 10⁻⁴) | +0,046 (44/48, p < 10⁻⁴) |
| Clínicas + TabPFN vs. clínicas + LightGBM | +0,023 (40/48, p < 10⁻⁴) | +0,007 (38/48, p < 10⁻⁴) |
| TS2TabPFN genérico vs. ROCKET clássico | −0,007 (p = 0,27) | −0,000 (p = 0,80) |

- **Maiores ganhos sobre o ROCKET (k = 10):** infartos e onda Q, de +0,13 a +0,24; PR longo, cerca de +0,18; sobrecargas, cerca de +0,10.
- **Única perda relevante:** extrassístole ventricular (−0,15).
- Sem os 9 diagnósticos definidos por limiar de uma medida (por exemplo, bradicardia), o quadro é o mesmo.
- A variação entre repetições foi ≤ 0,009.

## 7. Discussão

1. **O extrator é a peça decisiva do TS2TabPFN em ECG.**
   - Medidas clínicas superam as features genéricas em todos os cenários: +0,025 a +0,064 nas superclasses e +0,05 a +0,10 no few-shot.
   - Com features genéricas, o TS2TabPFN só empata com o ROCKET clássico. Isso é mais modesto que o artigo original, que relata paridade com o HIVE-COTE 2; parte da diferença pode vir das nossas escolhas (MiniRocket-PCA, TabPFN v2 no few-shot).
2. **Poucos exemplos é o regime em que a proposta mais rende.**
   - Com 5 exemplos, clínicas + TabPFN supera o ROCKET com 20.
   - Com 10, iguala o ROCKET com 50.
   - Isso é 4 a 5 vezes menos dados rotulados, o que importa para doenças raras.
3. **O TabPFN é o melhor classificador para essas medidas.**
   - Vence o LightGBM com margem maior quanto menos dados há.
   - Vence com folga os modelos lineares, o que sugere relações não lineares (limiares, combinações de derivações).
   - Com dados abundantes, a vantagem cai a ~0,002–0,004, a um custo ~400 vezes maior. Nesse regime, o LightGBM é a escolha prática.
4. **Os resultados são interpretáveis.**
   - Os ganhos se concentram onde o laudo usa exatamente essas medidas: onda Q no infarto, intervalo PR no BAV.
   - A falha em extrassístoles é explicável: as medidas vêm do batimento mediano e não veem eventos isolados.
5. **Ferramenta aberta:** o ECGDeli, que é gratuito, confirma a direção dos resultados, mas fica de 0,015 a 0,035 abaixo do 12SL comercial.

**Ligação com monitoramento de modelos (pesquisa do autor):** features clínicas têm unidade e faixa fisiológica conhecidas. Isso torna o monitoramento de *drift* nas entradas direto, ao contrário de milhares de features aleatórias do MiniRocket.

## 8. Limitações

- **O few-shot usou o TabPFN v2, não o 2.5,** porque o token não foi lido na execução. É preciso repetir com o 2.5.
- **Extrator genérico diferente do artigo.** Usamos MiniRocket + PCA, por memória, e não o MultiROCKET completo do artigo.
- **Uma divisão de teste por experimento.** Ainda não há validação cruzada nas 10 dobras nem validação em outra base.
- **As melhores medidas vêm de software comercial (12SL, Uni-G).**
- **Diagnósticos muito raros ficaram de fora,** porque têm menos de 20 casos de teste.

## 9. Próximos passos

1. Repetir o few-shot com o TabPFN 2.5 e incluir o MultiROCKET (+ RidgeCV e + TabPFN).
2. Acrescentar features de ritmo (intervalos RR, HRV) para cobrir extrassístoles e arritmias.
3. Validar em outra base de 12 derivações.
4. Regressão extrínseca: estimar a idade a partir do ECG, a tarefa em que o TS2TabPFN teve o resultado mais forte no artigo.

## 10. Reprodutibilidade

- **Código:** `ecg/src/ecgtab/`. Os scripts estão em `ecg/notebooks/`: `01_dados_e_features.py`, `02_comparacao.py` e `03_fewshot.py`.
- **Kaggle:** notebooks em `ecg/kaggle/`, com guia em `GUIA_KAGGLE.md`.
- **Tabelas de resultados:** `results/superclasses/` (Exp. 1 e 2) e `results/fewshot/` (Exp. 3).
- **Relatórios detalhados:** `relatorio_viabilidade_ecg.md` e `relatorio_fewshot_ecg.md`.
