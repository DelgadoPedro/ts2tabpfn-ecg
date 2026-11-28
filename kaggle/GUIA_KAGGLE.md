# Rodar o estudo ECG + TS2TabPFN no Kaggle

Arquivos desta pasta:
- `ecg_codigo.zip`: o código do projeto, gerado a partir do repositório (veja "Gerar o zip do código" abaixo);
- `ecg_tabpfn_kaggle.ipynb`: o notebook que baixa os dados, extrai as features e roda tudo.

Os dados (PTB-XL e PTB-XL+) **não** sobem do seu computador. O próprio Kaggle os baixa da PhysioNet e confere o SHA256.

## Parte A — Liberar o TabPFN 2.5, o modelo do artigo (uma vez só)

1. Abra https://ux.priorlabs.ai e crie uma conta (ou entre com a sua).
2. Na aba **Licenses**, leia e aceite a licença do TabPFN 2.5.
   - Confira nos termos as restrições de uso; o uso acadêmico costuma ser permitido.
   - Os seus dados não são enviados à Prior Labs: o modelo roda na GPU do Kaggle. Só o token é conferido.
3. Em https://ux.priorlabs.ai/account, copie a sua **API Key**.
   - Trate-a como uma senha: não cole em código nem em chat.

## Parte B — Preparar o Kaggle (uma vez só)

1. Crie uma conta em https://www.kaggle.com.
2. **Verifique o telefone** em Settings → Phone verification. Sem isso, não há GPU nem internet no notebook.
3. Suba o código como dataset:
   - **Create → New Dataset**;
   - arraste o `ecg_codigo.zip` (o Kaggle descompacta sozinho);
   - dê um nome, por exemplo `ecg-tabpfn-codigo`;
   - deixe como **Private** e clique em **Create**.
4. Importe o notebook:
   - **Create → New Notebook**;
   - menu **File → Import Notebook**;
   - escolha `ecg_tabpfn_kaggle.ipynb`.

## Parte C — Configurar o notebook

No painel da direita (ou no menu **Settings**):

1. **Accelerator:** `GPU T4 x2` (16 GB por GPU). A `GPU P100` também serve.
2. **Internet:** ligado (*On*).
3. **Add Input:** procure o seu dataset `ecg-tabpfn-codigo` e adicione.
4. **Add-ons → Secrets → Add a new secret:**
   - Label: `TABPFN_TOKEN`;
   - Value: a API Key da Parte A;
   - marque a caixinha para anexar o secret a este notebook.

Na primeira célula de código, você escolhe:
- `VERSAO_DESEJADA = "v2.5"` (artigo) ou `"v2"` (sem conta);
- `TABPFN_NEST = 8`, o padrão do pacote e o que o artigo usou, já que ele não ajusta nada. `4` é cerca de 2 vezes mais rápido, mas foge do artigo.

## Parte D — Rodar

1. **Primeiro um teste interativo.** Rode as células até a de *Teste rápido* com Shift+Enter.
   - Se aparecer `TabPFN ok`, a licença e a GPU estão funcionando.
   - Se der erro de licença, confira a Parte A (licença aceita?) e a Parte C, passo 4 (secret anexado?).
2. **Depois a rodada completa, sem precisar ficar olhando.**
   - Clique em **Save Version → Save & Run All (Commit)**.
   - O Kaggle roda tudo em segundo plano, por até 12 h. Pode fechar o navegador.
   - Você acompanha em **View Active Events**.
3. **Ao terminar**, abra a versão salva, vá na aba **Output** e baixe o `resultados_ecg.zip`. Ele contém:
   - `preds/`: as previsões de cada configuração;
   - `reports/tables/02_resultados.csv`: a AUC de cada configuração;
   - `reports/tables/02_comparacoes.json`: as comparações pareadas, com IC95 e p-valor;
   - `manifest_download.json`: a data do download e os hashes dos arquivos.

Descompacte o zip fora do repositório. As tabelas finais usadas nos relatórios estão em `results/`.

## Tempo e cota

- O Kaggle dá cerca de 30 h de GPU por semana, de graça.
- **Estimativa da rodada completa:**
  - download: cerca de 10 min;
  - features: cerca de 30–60 min;
  - grade e curva com o TabPFN: 1 a 3 h.

  O total deve caber em uma única execução. É só uma estimativa: não foi medida no Kaggle.
- **Para retomar uma rodada incompleta:** cada resultado é gravado assim que termina, e o script pula os que já existem. Coloque os `preds/` que você já tem em `data/interim/preds/`, gere o zip de novo e suba como uma nova versão do dataset.

---

# Gerar o zip do código

Na raiz do repositório, em PowerShell:

```powershell
Compress-Archive -Force -DestinationPath kaggle/ecg_codigo.zip -Path src, notebooks, README.md, requirements.txt
```

O zip não é versionado (está no `.gitignore`).

---

# Estudo few-shot (`ecg_fewshot_kaggle.ipynb`)

1. **Dataset:** no seu dataset, clique em **New Version** e suba o `ecg_codigo.zip` novo. Ele agora inclui `ecgtab/fewshot.py` e `notebooks/03_fewshot.py`.
2. **Notebook:** **Create → New Notebook → File → Import Notebook** → `ecg_fewshot_kaggle.ipynb`.
3. **Mesmas configurações de antes:**
   - Accelerator: **GPU T4 x2**. O few-shot usa as duas GPUs em paralelo.
   - Internet: On.
   - Input: o dataset (versão mais recente).
   - Secret: `TABPFN_TOKEN` anexado.
4. **Rodar:** **Save Version → Save & Run All (Commit)**.

O que esperar:
- **Duração:** estimativa de 6 a 9 h. Inclui ~1 h de download e features. Não foi medida no Kaggle.
- **Limite de tempo:** se chegar a 10,5 h, o notebook interrompe os experimentos sozinho e empacota o que já terminou. A ordem é por repetição, então o que termina primeiro é uma repetição completa de tudo.
- **Log:** a cada 5 min aparece `prontas: N/156`.
- **Resultado:** `resultados_fewshot.zip` na aba Output.
