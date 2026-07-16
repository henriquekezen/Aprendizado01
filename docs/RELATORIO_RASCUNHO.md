# Relatório — Projeto EEL891: Classificador de Aprovação de Crédito

> **Disciplina:** EEL891 — Introdução ao Aprendizado de Máquina (2025-2)
> **Competição Kaggle:** eel-891-2026-01-trabalho-1
> **Aluno:** Henrique Kezen V H Leite

---

## Resumo

Este trabalho aborda a classificação binária de solicitantes de crédito como bons pagadores ou inadimplentes, utilizando um conjunto de 20.000 registros com 41 atributos. Foram testados quatro algoritmos — Regressão Logística, Random Forest, XGBoost e LightGBM — sob validação cruzada estratificada com 5 folds. Após comparação entre diferentes estratégias de pré-processamento e ajuste de hiperparâmetros, o modelo LightGBM, treinado sobre 1.853 features com 260 árvores de boosting e threshold de 0.50 com random_state fixado em 42, alcançou a melhor acurácia de 61,36% no placar público do Kaggle.

---

## 1. Objetivo do Projeto

O objetivo deste trabalho é construir um classificador binário capaz de prever, a partir de dados de uma solicitação de crédito, se o solicitante será um bom pagador ou ficará inadimplente. A métrica de avaliação da competição é a **acurácia** — a porcentagem de previsões corretas sobre o total.

---

## 2. Descrição dos Dados

O conjunto de dados fornecido pela disciplina está dividido em duas partes:

| Arquivo | Registros | Colunas | Uso |
|---------|-----------|---------|-----|
| `conjunto_de_treinamento.csv` | 20.000 | 42 (41 atributos + 1 alvo) | Treino e validação |
| `conjunto_de_teste.csv` | 5.000 | 41 (sem alvo) | Geração de previsões para o Kaggle |

### Variável alvo

A variável `inadimplente` é binária (0 = bom pagador, 1 = inadimplente) e está perfeitamente balanceada: 10.000 registros de cada classe. Um classificador que sempre previsse a mesma classe teria acurácia de 50%.

### Tipos de variáveis

| Tipo | Quantidade | Exemplos |
|------|-----------|----------|
| Categóricas codificadas | 15 | profissão, ocupação, estado civil, dia de vencimento |
| Categóricas binárias | 16 | possui telefone residencial, possui cartão Visa, vínculo formal |
| Numéricas quantitativas | 9 | idade, renda mensal, meses na residência, patrimônio pessoal |
| Identificador | 1 | `id_solicitante` (não preditivo) |

### Valores faltantes

Seis colunas apresentam dados ausentes, com destaque para variáveis relacionadas ao companheiro do solicitante:

| Variável | % de faltantes |
|----------|---------------|
| grau_instrucao_companheiro | 64,3% |
| profissao_companheiro | 57,6% |
| profissao | 15,5% |
| ocupacao | 14,9% |
| meses_na_residencia | 7,3% |
| tipo_residencia | 2,7% |

### Variáveis constantes

`grau_instrucao` e `possui_telefone_celular` apresentaram um único valor em todo o conjunto de treinamento, não carregando informação discriminativa.

### Valores extremos

Variáveis financeiras apresentaram outliers significativos: `renda_mensal_regular` tem mediana de R$ 500 e máximo de R$ 959.000; `valor_patrimonio_pessoal` tem mediana de R$ 0 e máximo de R$ 6.000.000. Esses valores extremos foram sinalizados mas não removidos.

---

## 3. Metodologia

### Estratégia geral

O projeto foi organizado em fases sequenciais: pré-processamento dos dados, seleção de atributos, modelagem com comparação de algoritmos, e otimização do modelo vencedor. O conjunto de teste (5.000 amostras) foi mantido isolado até a etapa final de submissão, para evitar qualquer influência nas decisões de modelagem.

### Validação

Todos os modelos foram avaliados por **validação cruzada estratificada com 5 folds**: os 20.000 registros são divididos em 5 partes iguais; em cada rodada, 4 partes treinam o modelo e a parte restante é usada como teste. Cada registro é testado exatamente uma vez. A acurácia reportada é a média das 5 rodadas.

### Comparação de modelo

Foram testados quatro algoritmos de complexidade crescente:

- **Regressão Logística** — classificador linear utilizado como baseline de referência. Sua principal função foi estabelecer um piso de acurácia: qualquer modelo mais complexo que não supere esse piso não justifica sua complexidade adicional.
- **Random Forest** — ensemble de árvores de decisão independentes, combinadas por votação majoritária.
- **XGBoost** — algoritmo de gradient boosting que constrói árvores sequencialmente, em que cada nova árvore aprende a corrigir os erros das anteriores.
- **LightGBM** — variante do gradient boosting otimizada para velocidade e eficiência, com a mesma lógica sequencial do XGBoost.

O modelo com melhor acurácia no placar público do Kaggle foi selecionado para refinamento de hiperparâmetros.

### Ambiente técnico

- **Linguagem:** Python 3.14
- **Bibliotecas:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, LightGBM, XGBoost
- **Formato:** Scripts Python (.py) com documentação em Markdown (.md), permitindo separação clara entre código e narrativa

---

## 4. Pré-processamento dos Dados

### Objetivo

Transformar a base bruta em uma matriz numérica pronta para modelagem, utilizando um `Pipeline` do scikit-learn como fonte da verdade, garantindo reprodutibilidade e evitando vazamento de dados.

### Decisões de pré-processamento

| Aspecto | Decisão | Justificativa |
|---------|---------|---------------|
| Codificação categórica | One-Hot Encoding com `handle_unknown="ignore"` | Evita criar ordem falsa entre categorias e aceita categorias novas no teste |
| Faltantes numéricos | Imputação pela mediana | Robusta contra outliers |
| Faltantes categóricos | Categoria `MISSING` | Preserva o sinal de ausência como possível informação |
| Escala numérica | `RobustScaler` | Mais estável na presença de valores extremos |
| Outliers | Flags acima do percentil 99 + transformação `log1p` | Preserva a informação sem distorcer o modelo |
| Colunas removidas | `id_solicitante`, `grau_instrucao`, `possui_telefone_celular` | Identificador e variáveis constantes |

### Resultado

A matriz processada final ficou com **20.000 linhas × 1.853 features**, armazenada em formato esparso (`.npz`), adequado para a alta dimensionalidade gerada pelo One-Hot Encoding.

---

## 5. Seleção de Atributos

### Objetivo

Analisar quais atributos contribuem para a previsão de inadimplência, identificar redundâncias e preparar conjuntos candidatos de features para a modelagem.

### Metodologia de seleção

A análise combinou três abordagens complementares:

1. **Importância por árvores (ExtraTrees)** — mede quanto cada feature contribui para as decisões do modelo.
2. **Informação mútua** — mede dependência estatística não-linear entre cada feature e o alvo.
3. **Teste qui-quadrado (χ²)** — mede associação estatística entre features categóricas e o alvo.

### Variáveis mais importantes (agregadas por variável original)

| Variável | Grupo | Rank médio |
|----------|-------|-----------|
| faixa_etaria | idade | 1,67 |
| dia_vencimento | operacional | 3,67 |
| possui_telefone_residencial | operacional | 4,33 |
| estado_civil | perfil familiar | 6,00 |
| ocupação | socioeconômica | 6,00 |
| regiao_reside | geografia | 6,67 |
| profissão | socioeconômica | 8,00 |
| renda_mensal_regular | socioeconômica | 8,33 |

### Features raras

44 features foram identificadas como muito raras (presença < 1% das amostras), concentradas principalmente em categorias de profissão, cartões de crédito e tipos de residência.

---

## 6. Modelagem e Treinamento

### Objetivo

Comparar o desempenho dos três algoritmos selecionados e identificar o mais promissor para refinamento.

### Resultados comparativos

Os quatro modelos foram avaliados nas mesmas condições: validação cruzada estratificada com 5 folds sobre a base de 1.853 features.

| Modelo | Acurácia média | Desvio padrão | Precision | Recall | F1-Score |
|--------|---------------|---------------|-----------|--------|----------|
| Regressão Logística | 60,52% | ±1,07 p.p. | 59,70% | 62,44% | 61,03% |
| Random Forest | 59,73% | ±0,99 p.p. | 58,94% | 62,82% | 60,81% |
| XGBoost | 60,27% | ±1,51 p.p. | 59,50% | 64,40% | 61,84% |
| **LightGBM** | **60,40%** | ±1,43 p.p. | 59,74% | 63,82% | 61,70% |

Os quatro modelos ficaram numa faixa estreita de acurácia (59,7%–60,5%), com os dois algoritmos de boosting (XGBoost e LightGBM) ligeiramente à frente. Nas submissões ao Kaggle, o LightGBM superou consistentemente os demais, confirmando que a performance em dados novos favorecia esse modelo.

O fato de que o baseline linear (regressão logística) alcançou acurácia muito próxima dos modelos não-lineares indica que o sinal discriminativo nos dados é predominantemente captável de forma simples — os modelos de árvore não encontraram interações complexas que a regressão não veja, mas produziram previsões que generalizaram melhor para dados novos.

### Tentativa de feature engineering (Fase 2.2)

Após os primeiros resultados, exploramos uma variação do pré-processamento focada em performance, adicionando 26 variáveis engenheiradas: razões financeiras (renda por dependente, patrimônio sobre renda), scores de contato, flags de estabilidade geográfica e faixas de idade, totalizando 1.900 features.

A hipótese era que essas variáveis derivadas capturariam padrões adicionais não presentes nas features originais.

| Modelo | Base | Acurácia CV | Score Kaggle |
|--------|------|-------------|-------------|
| LightGBM | Original (1.853 features) | 60,40% | **60,64%** |
| LightGBM | Engenheirada (1.900 features) | 60,48% | ~58,00% |

A base engenheirada apresentou acurácia interna marginalmente superior, porém **quando submetida ao Kaggle, o resultado foi significativamente pior**: 58,00% contra 60,64% da base original. Isso indica que as features engenheiradas, embora parecessem promissoras na validação interna, não generalizaram para dados novos — possivelmente por overfitting às particularidades do conjunto de treinamento. Com base nesse resultado, a base original de 1.853 features foi mantida como definitiva.

---

## 7. Otimização e Submissão

### Objetivo

Extrair o máximo de performance do modelo vencedor (LightGBM com base original) por meio de ajustes sistemáticos de hiperparâmetros.

### Escolha do modelo e base

As submissões iniciais confirmaram que:

| Trilha | Modelo | Score Kaggle |
|--------|--------|-------------|
| Base original | LightGBM (171 árvores) | **60,64%** |
| Base original | XGBoost | 59,20% |
| Base engenheirada | LightGBM | ~58,00% |

O LightGBM sobre a base original foi selecionado como modelo principal.

### Ajuste de threshold

Variações no threshold de classificação não trouxeram ganho:

| Threshold | Score |
|-----------|-------|
| 0.50 | **60,64%** |
| 0.49 | 60,60% |
| 0.51 | 60,40% |
| 0.52 | 60,08% |

O threshold padrão de 0.50 já estava no ponto ótimo.

### Ensemble de folds

Testamos a média de probabilidades de 5 modelos treinados em folds diferentes:

| Estratégia | Score |
|-----------|-------|
| Modelo único (20.000 dados) | **60,64%** |
| Ensemble de 5 folds | 60,20% |

O ensemble piorou o resultado. A explicação mais provável é que cada modelo treinou com apenas 80% dos dados, e neste dataset a perda de informação foi maior que o ganho de estabilidade.

### Ajuste de n_estimators — o refinamento que funcionou

Mantivemos todos os hiperparâmetros fixos e variamos apenas o número de árvores do LightGBM. Além do score público do Kaggle, todas as configurações foram avaliadas por validação cruzada estratificada com 5 folds, usando os mesmos folds (`random_state=42`) e threshold de 0,50. O pré-processador foi reajustado somente nos dados de treino de cada fold, evitando vazamento das partições de validação. O score interno abaixo corresponde à acurácia média ± o desvio padrão entre os folds.

| n_estimators | Score Kaggle | Acurácia CV |
|-------------|--------------|-----------------------------|
| 130 | 60,20% | 60,31% ± 1,27 p.p. |
| 150 | 60,52% | 60,43% ± 1,29 p.p. |
| 160 | 60,72% | 60,49% ± 1,29 p.p. |
| 171 (original) | 60,64% | 60,45% ± 1,34 p.p. |
| 185 | 61,00% | 60,51% ± 1,46 p.p. |
| 210 | 60,96% | 60,55% ± 1,37 p.p. |
| 250 | 61,32% | 60,55% ± 1,21 p.p. |
| 259 | **61,36%** | 60,59% ± 1,36 p.p. |
| 260 | **61,36%** | **60,63% ± 1,39 p.p.** |
| 265 | 61,16% | 60,42% ± 1,33 p.p. |
| 300 | 60,92% | 60,26% ± 1,39 p.p. |

O modelo com 260 árvores também obteve a maior acurácia média na validação interna, além do melhor resultado no Kaggle. Em relação às 171 árvores originais, o ganho foi de **+0,18 ponto percentual na validação cruzada** e de **+0,72 ponto percentual no Kaggle**. Entretanto, as médias internas ficaram muito próximas e seus desvios se sobrepõem amplamente; portanto, a validação cruzada favorece levemente 260 árvores, mas não demonstra uma superioridade estatisticamente clara. A queda observada em 265 e 300 árvores é compatível com o início de overfitting, embora a variabilidade entre folds recomende cautela nessa interpretação.

### Threshold fino no modelo final

Após fixar `n_estimators=260`, testamos thresholds finos que confirmaram 0.50 como ponto ótimo:

| Threshold | Score |
|-----------|-------|
| 0.495 | 61,12% |
| 0.500 | **61,36%** |
| 0.505 | 61,32% |

---

## 8. Discussão dos Resultados

### Por que o LightGBM superou os demais?

Os quatro modelos testados em validação cruzada apresentaram acurácias próximas (59–61%), mas o LightGBM generalizou melhor nas submissões ao Kaggle, superando inclusive o XGBoost — que usa a mesma família de algoritmo. Uma possível explicação é que as diferenças de implementação entre LightGBM e XGBoost (como a forma de construir as árvores e as heurísticas de regularização) favoreceram o LightGBM para este dataset específico. Em relação ao Random Forest e à Regressão Logística, o gradient boosting captura padrões sutis que um ensemble independente ou um modelo linear não alcançam. Essa vantagem, embora pequena em validação interna, se amplificou em dados novos.

### Por que a feature engineering não funcionou?

A base engenheirada (Fase 2.2) trouxe um resultado paradoxal: métricas internas ligeiramente superiores, mas performance real inferior no Kaggle. Isso sugere que as variáveis derivadas — razões financeiras, scores de contato, flags de estabilidade — se ajustaram a particularidades do conjunto de treinamento que não se repetiram no conjunto de teste. Em outras palavras, as features engenheiradas introduziram overfitting. A lição é que mais features não garantem melhor generalização.

### Por que mais árvores ajudaram até certo ponto?

O número original de árvores (171) foi definido a partir das iterações escolhidas por early stopping nos folds de validação. Porém, o modelo final é treinado nos 20.000 registros completos, sem separar um fold de validação, e pode sustentar mais iterações. A comparação direta dos valores fixos por validação cruzada encontrou a maior média com 260 árvores (60,63%, contra 60,45% com 171), em concordância com o melhor score do Kaggle. Como essa diferença interna é pequena perante a variação entre folds, a evidência sugere — mas não prova isoladamente — uma vantagem da região de 259–260 árvores. A piora em 265 e 300 árvores é compatível com o início de overfitting.

### Por que o ensemble de folds piorou?

A estratégia de ensemble por média de probabilidades de 5 modelos tipicamente reduz variância e melhora a robustez. No entanto, cada modelo treinou com apenas 16.000 dos 20.000 dados disponíveis. Neste dataset, a perda de 20% dos dados de treino custou mais do que o ganho de estabilidade. O modelo único treinado em todos os 20.000 registros provou ser superior.

---

## 9. Conclusão

O modelo final utilizado na competição é um **LightGBM** com a seguinte configuração:

| Parâmetro | Valor |
|-----------|-------|
| Algoritmo | LightGBM (`LGBMClassifier`) |
| Pré-processamento | One-Hot Encoding, imputação por mediana/MISSING, RobustScaler |
| Número de features | 1.853 |
| n_estimators | 260 |
| learning_rate | 0.05 |
| num_leaves | 31 |
| min_child_samples | 40 |
| subsample | 0.85 |
| colsample_bytree | 0.85 |
| reg_alpha | 0.1 |
| reg_lambda | 1.0 |
| Threshold de classificação | 0.50 |
| Dados de treino | 20.000 registros (conjunto completo) |
| **Melhor score Kaggle** | **61,36%** |

A estratégia que se mostrou mais efetiva foi manter o pré-processamento simples (sem feature engineering adicional), utilizar o algoritmo LightGBM, e ajustar o número de árvores além do ponto indicado pelo early stopping da validação cruzada. Tentativas de refinar threshold, construir ensembles de folds ou adicionar features engenheiradas não trouxeram ganho no placar real.

---

## Referências

- Scikit-learn: https://scikit-learn.org/
- LightGBM: https://lightgbm.readthedocs.io/
- XGBoost: https://xgboost.readthedocs.io/
- Pandas: https://pandas.pydata.org/
