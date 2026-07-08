# 📋 PLANO BASE — Projeto EEL891: Classificador de Aprovação de Crédito

> **Disciplina:** EEL891 — Introdução ao Aprendizado de Máquina (2025-2)  
> **Competição Kaggle:** [eel-891-2026-01-trabalho-1](https://www.kaggle.com/competitions/eel-891-2026-01-trabalho-1)  
> **Prazo:** ~16 dias restantes (iniciado em 02/07/2026)  
> **Aluno:** *(preencher)*  
> **Versão do documento:** 1.0 — 02/07/2026

---
codex resume 019f2580-dc27-77b0-918b-bdfaaef64edf
## 1. Objetivo do Projeto

Construir um **classificador binário** que, a partir dos dados de uma solicitação de crédito, preveja se o solicitante será um **bom pagador** (honrará o pagamento) ou ficará **inadimplente** (não conseguirá pagar).

### 1.1. O que é um classificador binário?

Um classificador binário é um modelo matemático que aprende padrões a partir de exemplos históricos onde o resultado já é conhecido ("bom pagador" ou "inadimplente"). Depois de aprender esses padrões, ele é capaz de prever o resultado para novos dados que nunca viu antes.

**Analogia simples:** Imagine que você entrevista 20.000 pessoas que já pegaram empréstimo. Você sabe quais pagaram e quais não pagaram. Você começa a notar padrões: "pessoas com renda alta e poucas dívidas costumam pagar", "pessoas com muitos dependentes e sem telefone fixo têm maior chance de não pagar". O classificador faz exatamente isso, mas de forma matemática e muito mais precisa.

### 1.2. Dados disponíveis

| Arquivo | Descrição | Quantidade |
|---------|-----------|------------|
| `conjunto_de_treinamento.csv` | Dados históricos com resultado conhecido (bom/mau pagador) | 20.000 amostras |
| `conjunto_de_teste.csv` | Dados para previsão (resultado oculto no Kaggle) | 5.000 amostras |
| `dicionario_de_dados.xlsx` | Descrição de cada coluna dos CSVs | — |
| `exemplo_arquivo_de_saida.csv` | Formato esperado para submissão ao Kaggle | — |

### 1.3. Métrica de avaliação

- **Acurácia** (accuracy): porcentagem de previsões corretas sobre o total.
- Fórmula: `Acurácia = (Previsões Corretas) / (Total de Previsões) × 100%`
- Exemplo: se de 5.000 previsões eu acertar 4.250, minha acurácia é 85%.

### 1.4. Variáveis do conjunto de dados

O conjunto de dados contém **41 colunas** (40 atributos + 1 variável alvo no treinamento):

| # | Coluna | Tipo Provável | Descrição Resumida |
|---|--------|---------------|--------------------|
| 1 | `id_solicitante` | ID | Identificador único (não preditivo) |
| 2 | `produto_solicitado` | Categórica | Tipo de produto de crédito |
| 3 | `dia_vencimento` | Numérica | Dia do vencimento escolhido |
| 4 | `forma_envio_solicitacao` | Categórica | Presencial / Internet / etc. |
| 5 | `tipo_endereco` | Categórica | Tipo de endereço informado |
| 6 | `sexo` | Categórica | M / F |
| 7 | `idade` | Numérica | Idade do solicitante |
| 8 | `estado_civil` | Categórica | Estado civil (codificado) |
| 9 | `qtde_dependentes` | Numérica | Quantidade de dependentes |
| 10 | `grau_instrucao` | Categórica | Nível de escolaridade (codificado) |
| 11 | `nacionalidade` | Categórica | Código de nacionalidade |
| 12 | `estado_onde_nasceu` | Categórica | UF de nascimento |
| 13 | `estado_onde_reside` | Categórica | UF de residência |
| 14 | `possui_telefone_residencial` | Categórica (binária) | Y / N |
| 15 | `codigo_area_telefone_residencial` | Numérica/Categ. | DDD do telefone |
| 16 | `tipo_residencia` | Categórica | Tipo de moradia |
| 17 | `meses_na_residencia` | Numérica | Tempo na residência atual |
| 18 | `possui_telefone_celular` | Categórica (binária) | Y / N |
| 19 | `possui_email` | Numérica/Categ. | Se possui e-mail |
| 20 | `renda_mensal_regular` | Numérica | Renda mensal |
| 21 | `renda_extra` | Numérica | Renda adicional |
| 22-26 | `possui_cartao_*` | Categórica (binária) | Visa, Master, Diners, Amex, outros |
| 27 | `qtde_contas_bancarias` | Numérica | Nº de contas bancárias |
| 28 | `qtde_contas_bancarias_especiais` | Numérica | Nº de contas especiais |
| 29 | `valor_patrimonio_pessoal` | Numérica | Patrimônio declarado |
| 30 | `possui_carro` | Categórica (binária) | 0 / 1 |
| 31 | `vinculo_formal_com_empresa` | Categórica (binária) | Y / N |
| 32 | `estado_onde_trabalha` | Categórica | UF do trabalho |
| 33 | `possui_telefone_trabalho` | Categórica (binária) | Y / N |
| 34 | `codigo_area_telefone_trabalho` | Numérica/Categ. | DDD do trabalho |
| 35 | `meses_no_trabalho` | Numérica | Tempo no emprego atual |
| 36 | `profissao` | Categórica | Código da profissão |
| 37 | `ocupacao` | Categórica | Código da ocupação |
| 38 | `profissao_companheiro` | Categórica | Profissão do cônjuge |
| 39 | `grau_instrucao_companheiro` | Categórica | Escolaridade do cônjuge |
| 40 | `local_onde_reside` | Numérica | Código do local |
| 41 | `local_onde_trabalha` | Numérica | Código do local |
| — | `inadimplente` | **Variável Alvo** | *(só no treinamento)* 0=bom pagador, 1=inadimplente |

> **Nota:** Os tipos marcados como "Tipo Provável" serão confirmados na Fase 1, após cruzar com o dicionário de dados. Colunas como `codigo_area_*` podem ser numéricas na forma mas categóricas no significado (um DDD 21 não é "maior" que um DDD 11).

---

## 2. Decisões Técnicas Tomadas

### 2.1. Ambiente de desenvolvimento

**Decisão: Scripts Python (.py) + Documentação em Markdown (.md)**

Consideramos o uso de Jupyter Notebook / Google Colab / Kaggle Notebook, mas optamos por trabalhar com **scripts Python puros** e **documentação em Markdown separada**, pelos seguintes motivos:

#### Vantagens dos Notebooks (Google Colab, Jupyter, Kaggle) que consideramos:
1. **Código + saída lado a lado**: Você executa uma célula e vê o resultado (gráfico, tabela, texto) imediatamente abaixo. Isso é excelente para exploração de dados.
2. **Gráficos inline**: Gráficos aparecem dentro do documento, sem precisar salvar/abrir arquivos separados.
3. **Narrativa integrada**: Você pode escrever texto explicativo (em Markdown!) entre as células de código, criando um documento que é ao mesmo tempo código e relatório.
4. **Reprodutibilidade fácil**: O professor pode clicar "Run All" e ver tudo rodando.
5. **Google Colab não precisa de instalação**: Roda no navegador, com GPU grátis se necessário.
6. **É o padrão da área**: Na ciência de dados, notebooks são a ferramenta mais comum.

#### Por que escolhemos não usar Notebooks:
1. **Controle da documentação**: A abordagem MD nos dá total controle sobre a narrativa do relatório, permitindo rascunhar, reorganizar e refinar livremente.
2. **Separação de responsabilidades**: Código fica em `.py` (limpo, executável, testável), documentação fica em `.md` (rica, editável).
3. **Menor complexidade**: Sem necessidade de aprender mais uma ferramenta.
4. **Versioning mais simples**: Arquivos `.md` e `.py` são fáceis de comparar e versionar.
5. **Entrega aceita em PDF**: O enunciado permite PDF separado, não exige notebook.

> **Nota para o relatório:** Gráficos serão gerados pelos scripts Python e salvos na pasta `graficos/`. Os MDs referenciam esses gráficos e serão compilados em PDF no final.

### 2.2. Linguagem e versão

- **Python 3.14** (versão instalada localmente)
- Bibliotecas principais: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, XGBoost/LightGBM

### 2.3. Arquivos incluídos no projeto inicialmente

| Arquivo | Incluir agora? | Motivo |
|---------|:-:|--------|
| `conjunto_de_treinamento.csv` | ✅ Sim | É a base do trabalho — os 20.000 dados com resultado conhecido |
| `dicionario_de_dados.xlsx` | ✅ Sim | Essencial para entender o significado de cada coluna |
| `exemplo_arquivo_de_saida.csv` | ✅ Sim | Precisamos saber o formato de submissão desde o início |
| `conjunto_de_teste.csv` | ❌ Não (por enquanto) | Só usaremos na Fase 5, quando formos gerar previsões para o Kaggle |

> **Raciocínio:** O conjunto de teste (5.000 amostras avaliativas) não deve ser tocado até termos um modelo otimizado. Olhar para ele cedo demais pode nos influenciar inconscientemente (data leakage intelectual). Ele será incorporado apenas na etapa de submissão.

### 2.4. Filosofia de documentação

**"Tudo documentado: o que pensamos, tentamos, erramos e acertamos."**

Cada fase gerará documentação que inclui:
- **Decisões tomadas** e suas justificativas
- **Hipóteses** que tínhamos antes de analisar
- **Resultados** obtidos (incluindo os ruins!)
- **Erros e becos sem saída** — o que tentamos e não funcionou
- **Aprendizados** — o que cada tentativa nos ensinou

O relatório final será a compilação dessas documentações de fase, não um documento escrito do zero no fim. Isso garante fidelidade ao processo real e riqueza de conteúdo.

---

## 3. As 5 Fases do Projeto

### Visão Geral

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                        PIPELINE DO PROJETO                                  │
│                                                                              │
│  FASE 1          FASE 2              FASE 3            FASE 4      FASE 5   │
│  Entendimento    Pré-processamento   Seleção de        Modelagem   Otimiz.  │
│  dos Dados  ──►  dos Dados      ──►  Atributos    ──►  e Treino ──►e Subm.  │
│                                                                              │
│  ▪ Carregar      ▪ Valores faltantes ▪ Correlações     ▪ Baseline  ▪ Hiper. │
│  ▪ Explorar      ▪ Codificação       ▪ Importância     ▪ Modelos   ▪ Feat.  │
│  ▪ Visualizar    ▪ Normalização      ▪ Redundância     ▪ Valid.    ▪ Kaggle │
│  ▪ Documentar    ▪ Outliers          ▪ Seleção final   ▪ Comparar  ▪ Iterar │
│                                                                              │
│  Docs gerados:   Docs gerados:       Docs gerados:     Docs:       Docs:   │
│  fase1.md        fase2.md            fase3.md          fase4.md    fase5.md  │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

### FASE 1 — Entendimento dos Dados (Exploração Inicial)

**Objetivo:** Conhecer profundamente os dados antes de qualquer manipulação.

**O que faremos:**
1. Carregar `conjunto_de_treinamento.csv` com Pandas
2. Estudar o `dicionario_de_dados.xlsx` para entender cada coluna
3. Gerar estatísticas descritivas (média, mediana, desvio padrão, min, max)
4. Analisar a distribuição da variável alvo (proporção bom/mau pagador)
5. Identificar valores faltantes em cada coluna
6. Classificar cada variável como numérica ou categórica
7. Gerar visualizações iniciais (histogramas, contagens)

**Conceitos-chave explicados:**
- **Estatísticas descritivas:** Resumo numérico dos dados. Média = valor típico. Mediana = valor do meio (mais robusto a extremos). Desvio padrão = o quanto os valores variam.
- **Variável alvo (target):** A coluna que queremos prever — neste caso, `inadimplente`.
- **Valores faltantes (missing values):** Células vazias na planilha. Modelos de ML geralmente não aceitam dados faltantes, então precisaremos tratá-los na Fase 2.

**Entregáveis:**
- Script: `src/fase1_exploracao.py`
- Documentação: `docs/FASE1_EXPLORACAO.md`
- Gráficos: salvos em `graficos/fase1/`

---

### FASE 2 — Pré-processamento dos Dados

**Objetivo:** Transformar os dados brutos em um formato que os modelos de ML consigam processar.

**O que faremos:**
1. Tratar valores faltantes (preencher ou remover)
2. Codificar variáveis categóricas (transformar texto em números)
3. Normalizar/padronizar variáveis numéricas quando necessário
4. Identificar e tratar outliers (valores extremos)
5. Remover colunas inúteis (como `id_solicitante`)

**Conceitos-chave explicados:**
- **Codificação categórica:** Modelos trabalham com números. "Masculino"/"Feminino" precisa virar 0/1. Há duas formas principais:
  - *Label Encoding:* cada categoria vira um número (A=0, B=1, C=2). Simples, mas implica uma ordem que pode não existir.
  - *One-Hot Encoding:* cada categoria vira uma coluna binária separada (coluna_A=0/1, coluna_B=0/1). Não cria ordem falsa, mas aumenta a quantidade de colunas.
- **Normalização:** Colocar todas as variáveis na mesma escala. Renda vai de 0 a 50.000, idade vai de 18 a 80. Sem normalização, o modelo pode dar mais importância à renda simplesmente porque os números são maiores.
- **Outliers:** Valores extremos que podem distorcer o modelo. Ex: uma renda de R$ 999.999 em meio a rendas de R$ 1.000 a R$ 10.000.

**Entregáveis:**
- Script: `src/fase2_preprocessamento.py`
- Documentação: `docs/FASE2_PREPROCESSAMENTO.md`

---

### FASE 3 — Análise e Seleção de Atributos

**Objetivo:** Descobrir quais variáveis são mais úteis para prever inadimplência e quais podem ser descartadas.

**O que faremos:**
1. Calcular correlação entre cada variável e a variável alvo
2. Visualizar distribuições separadas por classe (bom vs mau pagador)
3. Gerar matriz de correlação (heatmap)
4. Usar importância de features via Random Forest preliminar
5. Eliminar variáveis redundantes ou irrelevantes
6. Testar criação de novas variáveis (feature engineering inicial)

**Conceitos-chave explicados:**
- **Correlação:** Mede o grau de relação linear entre duas variáveis. Vai de -1 a +1. Valores próximos de 0 indicam pouca relação.
- **Importância de features (feature importance):** Alguns modelos, como Random Forest, conseguem dizer quais variáveis foram mais úteis para fazer previsões. Isso nos ajuda a escolher as melhores.
- **Overfitting:** Quando o modelo "decora" os dados de treino em vez de aprender padrões gerais. Acontece quando usamos variáveis demais, o modelo fica muito complexo, ou treinamos por tempo demais. Seleção de atributos ajuda a evitar isso.

**Entregáveis:**
- Script: `src/fase3_selecao_atributos.py`
- Documentação: `docs/FASE3_SELECAO_ATRIBUTOS.md`
- Gráficos: salvos em `graficos/fase3/`

---

### FASE 4 — Modelagem e Treinamento

**Objetivo:** Testar diferentes algoritmos de classificação e avaliar qual funciona melhor.

**Modelos planejados (do mais simples ao mais avançado):**

| Modelo | O que é? | Por que testar? |
|--------|----------|-----------------|
| **Regressão Logística** | Apesar do nome, é um classificador. Calcula a probabilidade de ser inadimplente baseado numa combinação linear dos atributos. | Baseline simples, rápido, interpretável. Nos dá uma referência mínima. |
| **Random Forest** | Cria centenas de árvores de decisão (cada uma com uma visão parcial dos dados) e combina as previsões por votação. | Robusto, lida naturalmente com variáveis categóricas, difícil de "estragar". |
| **XGBoost / LightGBM** | Versão avançada de árvores de decisão que aprende com os erros da árvore anterior. | Historicamente, o melhor modelo para dados tabulares em competições Kaggle. |
| **SVM** | Encontra a melhor fronteira de separação entre as duas classes num espaço de alta dimensão. | Bom quando os dados são bem separáveis, funciona bem com normalização. |
| **Ensemble (votação)** | Combina previsões de vários modelos e decide por maioria. | A sabedoria coletiva de vários modelos costuma ser melhor que qualquer um sozinho. |

**Método de validação: Validação Cruzada (Cross-Validation)**

Como funciona (5-fold):
1. Dividimos os 20.000 dados em 5 partes iguais de 4.000
2. Treinamos o modelo com 4 partes (16.000) e testamos na 5ª (4.000)
3. Repetimos 5 vezes, cada vez testando em uma parte diferente
4. A acurácia final é a **média** das 5 tentativas

Isso evita que tenhamos sorte ou azar numa divisão específica e nos dá uma estimativa confiável.

**Entregáveis:**
- Script: `src/fase4_modelagem.py`
- Documentação: `docs/FASE4_MODELAGEM.md`
- Tabela comparativa de resultados

---

### FASE 5 — Otimização e Submissão

**Objetivo:** Extrair o máximo de performance do melhor modelo e submeter ao Kaggle.

**O que faremos:**
1. Ajustar hiperparâmetros do(s) melhor(es) modelo(s) via GridSearch/RandomizedSearch
2. Experimentar feature engineering avançado
3. Treinar modelo final com **todos** os 20.000 dados de treinamento
4. Carregar o `conjunto_de_teste.csv` (as 5.000 amostras)
5. Gerar previsões e salvar no formato do Kaggle
6. Submeter e analisar resultado
7. Iterar se necessário

**Conceitos-chave explicados:**
- **Hiperparâmetros:** Configurações que nós definimos antes do treinamento. Exemplo: em Random Forest, "quantas árvores usar?" (100? 500? 1000?), "qual a profundidade máxima de cada árvore?" (5? 10? sem limite?). O ajuste desses valores pode melhorar a acurácia em vários pontos percentuais.
- **GridSearchCV:** Testa todas as combinações possíveis de hiperparâmetros e retorna a melhor. Mais lento, mais completo.
- **RandomizedSearchCV:** Testa combinações aleatórias. Mais rápido, quase tão bom quanto GridSearch.
- **Feature Engineering:** Criar novas variáveis a partir das existentes. Ex: `razao_divida_renda = valor_emprestimo / renda_mensal`. Pode capturar padrões que as variáveis originais sozinhas não capturam.

**Entregáveis:**
- Script: `src/fase5_otimizacao.py`
- Documentação: `docs/FASE5_OTIMIZACAO.md`
- Submissões: `submissions/submission_vN.csv`

---

## 4. Estrutura do Projeto

```
..APRENDIZADO/
│
├── data/                              # Dados do projeto
│   ├── conjunto_de_treinamento.csv    # 20.000 amostras com resultado ✅ (Fase 1)
│   ├── dicionario_de_dados.xlsx       # Descrição das colunas ✅ (Fase 1)
│   ├── exemplo_arquivo_respostas.csv  # Formato de submissão ✅ (Fase 1)
│   └── conjunto_de_teste.csv          # 5.000 amostras sem resultado ❌ (só na Fase 5)
│
├── src/                               # Scripts Python
│   ├── fase1_exploracao.py
│   ├── fase2_preprocessamento.py
│   ├── fase2_transformers.py          # Transformers customizados (sklearn-compatible)
│   ├── fase3_selecao_atributos.py
│   ├── fase4_modelagem.py
│   └── fase5_otimizacao.py
│
├── docs/                              # Documentação (vira relatório)
│   ├── PLANO_BASE.md                  # ★ Este documento
│   ├── FASE1_EXPLORACAO.md
│   ├── FASE2_PREPROCESSAMENTO.md
│   ├── FASE3_SELECAO_ATRIBUTOS.md
│   ├── FASE4_MODELAGEM.md
│   ├── FASE5_OTIMIZACAO.md
│   └── RELATORIO_FINAL.md            # Compilação final → exportar para PDF
│
├── graficos/                          # Gráficos gerados pelos scripts
│   ├── fase1/
│   ├── fase3/
│   └── fase5/
│
├── artifacts/                         # Artefatos serializados por fase
│   └── fase2/
│       ├── preprocessador.joblib      # Pipeline sklearn serializado
│       ├── X_treino_processado.npz    # Matriz de features (esparsa)
│       ├── y_treino.csv               # Variável alvo isolada
│       ├── features_processadas.csv   # Nomes das 1853 features
│       └── metadata.json             # Metadados e parâmetros da execução
│
├── submissions/                       # Arquivos de submissão ao Kaggle
│   └── submission_v1.csv
│
└── README.md                          # Visão geral do projeto
```

---

## 5. Cronograma

| Período | Fase | Atividades Principais | Duração |
|---------|------|-----------------------|---------|
| 02-04/Jul | Fase 1 | Carregar dados, explorar, visualizar, documentar | 3 dias |
| 05-07/Jul | Fase 2 | Pré-processamento completo | 3 dias |
| 08-09/Jul | Fase 3 | Análise e seleção de atributos | 2 dias |
| 10-13/Jul | Fase 4 | Testar modelos, validação cruzada, comparar | 4 dias |
| 14-16/Jul | Fase 5 | Otimização, submissão, iteração | 3 dias |
| 17-18/Jul | — | Relatório final, revisão, entrega | 2 dias |

> **Nota:** O cronograma é flexível. Fases podem se sobrepor e iterações são esperadas.

---

## 6. Entregáveis Finais (para o Professor)

Conforme o enunciado:
1. **ID no Kaggle** (informar por e-mail)
2. **Código-fonte** — pasta `src/` com todos os scripts
3. **Relatório** — PDF compilado a partir dos MDs documentados ao longo do projeto

E-mail de entrega: heraldo@poli.ufrj.br

---

## 7. Registro de Decisões

| Data | Decisão | Justificativa |
|------|---------|---------------|
| 02/07/2026 | Usar Python puro (.py) + Markdown (.md) em vez de Notebooks | Maior controle sobre documentação, menor complexidade, entrega aceita em PDF |
| 02/07/2026 | Não incluir conjunto_de_teste.csv inicialmente | Evitar viés; dados de teste só serão usados para submissão final |
| 02/07/2026 | Incluir treinamento + dicionário + exemplo de saída desde o início | Necessários para entendimento e planejamento |
| 02/07/2026 | Documentar tudo (erros, tentativas, raciocínios) | Relatório deve refletir o processo completo de aprendizado |
| 02/07/2026 | Testar 5 tipos de modelos | Abordagem comparativa maximiza chances de bom resultado |
| 02/07/2026 | Criar pasta `artifacts/` para artefatos serializados por fase | Pipelines, matrizes e metadados devem ser persistidos em disco para reutilização entre fases e reprodutibilidade, evitando reprocessamento e data leakage |

---

## 8. Próximo Passo

**→ Iniciar a Fase 1: Exploração dos Dados**

Ações imediatas:
1. Mover os 3 arquivos iniciais para `data/`
2. Instalar bibliotecas necessárias (`pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm openpyxl`)
3. Criar e executar `src/fase1_exploracao.py`
4. Documentar achados em `docs/FASE1_EXPLORACAO.md`
