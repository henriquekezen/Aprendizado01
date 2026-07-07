# Fase 3 - Plano Inicial de Analise e Selecao de Atributos

## Objetivo

Analisar quais atributos contribuem para prever `inadimplente`, identificar redundancias e riscos de overfitting, e preparar conjuntos candidatos de features para a Fase 4.

A Fase 3 nao deve escolher o modelo final. Ela deve produzir evidencia tecnica e etica para que a modelagem compare alternativas com validacao cruzada.

## Premissa Importante

Antes da implementacao definitiva da Fase 3, a revisao descrita em `docs/FASE2_REVISAO.md` deve ser considerada. A selecao de atributos deve trabalhar com uma visao eticamente classificada das variaveis, especialmente para:

- variaveis sensiveis diretas;
- proxies geograficos;
- geografia agregada;
- idade transformada em faixa etaria;
- features de estabilidade/mobilidade.

## Entradas Planejadas

A Fase 3 devera ler artefatos da versao revisada do pre-processamento:

- matriz processada de treino;
- vetor alvo `inadimplente`;
- nomes das features processadas;
- metadados do pipeline;
- tabela de mapeamento entre feature processada e variavel original;
- classificacao etica de cada variavel.

Se a revisao da Fase 2 ainda nao tiver sido implementada, a Fase 3 pode usar os artefatos atuais apenas para uma analise preliminar, sem recomendacao final.

## Saidas Planejadas

Artefatos:

- `artifacts/fase3/ranking_features.csv`
- `artifacts/fase3/ranking_variaveis_originais.csv`
- `artifacts/fase3/importancia_por_grupo_etico.csv`
- `artifacts/fase3/features_sem_sensiveis.csv`
- `artifacts/fase3/features_sem_sensiveis_sem_geografia.csv`
- `artifacts/fase3/features_balanceadas.csv`
- `artifacts/fase3/variaveis_auditoria_referencia.csv`
- `artifacts/fase3/metadata.json`

Graficos:

- `graficos/fase3/top_features_importancia.png`
- `graficos/fase3/top_variaveis_originais.png`
- `graficos/fase3/importancia_por_grupo_etico.png`
- `graficos/fase3/cardinalidade_vs_importancia.png`
- `graficos/fase3/comparacao_conjuntos_candidatos.png`

Documentacao:

- `docs/FASE3_SELECAO_ATRIBUTOS.md`

## Classificacao dos Atributos

Cada feature processada deve ser mapeada para:

| Campo | Descricao |
| --- | --- |
| `feature_processada` | Nome apos pre-processamento. |
| `variavel_original` | Coluna original ou feature derivada. |
| `tipo_tecnico` | Numerica, one-hot, log1p, flag p99, faixa, estabilidade. |
| `grupo_etico` | Sensivel direta, proxy geografico, geografia agregada, socioeconomica, operacional, estabilidade. |
| `uso_recomendado` | Auditoria, candidato, balanceado, excluir do final. |

Classificacao inicial:

| Grupo etico | Variaveis | Regra |
| --- | --- | --- |
| Sensivel direta | `sexo`, `nacionalidade`, `estado_onde_nasceu` | Auditoria apenas. |
| Idade controlada | `faixa_etaria` | Pode entrar no balanceado. |
| Geografia agregada | `regiao_reside` | Pode entrar no balanceado se passar ablacoe. |
| Proxy geografico | `estado_onde_trabalha`, DDDs, localidades granulares | Usar para auditoria/ablacoe; nao no compacto final. |
| Estabilidade/mobilidade | `mora_onde_nasceu`, `trabalha_onde_reside` | Pode ser testado, com cuidado interpretativo. |
| Socioeconomica | renda, patrimonio, trabalho, contas, cartoes, residencia | Uso normal, com analise de importancia. |
| Operacional | produto, dia de vencimento, forma de envio, email, telefone | Uso normal. |

## Metodos de Analise

### 1. Analise de frequencia e variancia

Objetivo:

- detectar features constantes ou quase constantes;
- detectar one-hot extremamente rara;
- identificar risco de overfitting por categorias com poucos exemplos.

Uso:

- features raras demais podem ser removidas do conjunto compacto;
- categorias raras de geografia granular devem ser marcadas como risco alto.

### 2. Ranking estatistico

Metodos planejados:

- `mutual_info_classif` para relacoes nao lineares;
- `chi2` para features nao negativas, quando aplicavel;
- associacao simples entre feature e alvo para one-hot.

Pros:

- rapido;
- bom para triagem inicial;
- ajuda a explicar sinais individuais.

Contras:

- pode supervalorizar categorias raras;
- nao captura interacoes complexas entre variaveis.

### 3. Importancia por modelo de arvores

Metodo planejado:

- `ExtraTreesClassifier` ou `RandomForestClassifier` preliminar.

Pros:

- captura nao linearidade;
- lida bem com muitos atributos;
- gera importancia comparavel entre features.

Contras:

- pode favorecer variaveis de alta cardinalidade;
- importancia nao implica causalidade;
- nao garante ausencia de vies.

### 4. Agregacao por variavel original

Como one-hot cria muitas colunas, a Fase 3 deve somar ou agregar importancia por variavel original.

Exemplo:

- todas as features derivadas de `regiao_reside` devem compor uma importancia agregada de `regiao_reside`;
- todas as features derivadas de `local_onde_reside`, se usadas em auditoria, devem compor uma importancia agregada separada.

Isso evita interpretar apenas categorias isoladas e permite comparar grupos inteiros.

### 5. Analise etica por grupo

Calcular:

- importancia total de variaveis sensiveis;
- importancia total de proxies geograficos;
- importancia total de geografia agregada;
- importancia total de variaveis socioeconomicas;
- importancia total de variaveis operacionais.

Regra:

- variavel sensivel ou proxy com alta importancia vira alerta;
- alerta exige teste de ablacoe;
- alta performance baseada em proxy forte nao deve ser aceita sem justificativa.

## Conjuntos Candidatos Para a Fase 4

### 1. `variaveis_auditoria_referencia`

Contem variaveis sensiveis e proxies fortes em tabela separada, alinhada por `id_solicitante`, apenas para auditoria.

Uso:

- auditar vies;
- cruzar erros do modelo com grupos sensiveis;
- apoiar analise etica sem colocar essas variaveis na matriz de treino.

Regra: variaveis sensiveis diretas nao entram no modelo, salvo pedido explicito futuro.

### 2. `features_sem_sensiveis`

Remove:

- `sexo`;
- `nacionalidade`;
- `estado_onde_nasceu`;
- outras variaveis marcadas como sensiveis diretas.

Uso:

- comparar impacto da retirada de sensiveis diretas.

### 3. `features_sem_sensiveis_sem_geografia`

Remove:

- sensiveis diretas;
- geografia agregada;
- geografia granular;
- proxies geograficos.

Uso:

- medir dependencia geral do modelo em geografia.

### 4. `features_balanceadas`

Conjunto recomendado como candidato principal.

Inclui:

- variaveis socioeconomicas;
- variaveis operacionais;
- `faixa_etaria`;
- `regiao_reside`, se passar nos testes;
- flags de estabilidade/mobilidade, se nao se comportarem como proxy forte.

Remove:

- `sexo`;
- `nacionalidade`;
- `estado_onde_nasceu`;
- idade bruta;
- DDDs;
- `local_onde_reside`;
- `local_onde_trabalha`;
- `estado_onde_trabalha`, salvo experimento separado.

## Criterio de Decisao Para a Fase 4

A Fase 3 prepara os conjuntos. A decisao final deve ser feita na Fase 4 por validacao cruzada.

Criterio inicial:

- se `features_balanceadas` perder pouco em relacao a conjuntos experimentais futuros, escolher `features_balanceadas`;
- se a perda for maior, investigar quais grupos explicam o ganho;
- se o ganho vier principalmente de variaveis sensiveis ou proxies fortes, nao aceitar o conjunto completo sem justificativa forte;
- se geografia granular gerar ganho pequeno, remover;
- se geografia granular gerar ganho alto, investigar overfitting e desigualdade antes de qualquer uso final.

O limite numerico de "perder pouco" sera definido mais tarde, durante refining/modelagem, com resultados reais de validacao cruzada.

## Testes de Ablacao Planejados

Na Fase 4, comparar:

1. modelo completo;
2. modelo sem sensiveis;
3. modelo sem sensiveis e sem geografia;
4. modelo balanceado com geografia agregada.

Observacao: "modelo completo" nao inclui variaveis sensiveis diretas, a menos que isso seja explicitamente pedido no futuro. Por padrao, sensiveis ficam apenas em tabela de auditoria.

Metricas:

- acuracia media em validacao cruzada;
- desvio padrao entre folds;
- diferenca de acuracia entre conjuntos;
- importancia de grupos sensiveis/proxy;
- estabilidade dos rankings.

## Riscos e Cuidados

| Risco | Mitigacao |
| --- | --- |
| Overfitting por localidade granular | Remover do compacto/final e testar por ablacoe. |
| Discriminacao direta por sensiveis | Usar `sexo`, `nacionalidade` e `estado_onde_nasceu` apenas para auditoria. |
| Discriminacao indireta por geografia | Preferir `regiao_reside`, testar sem geografia e documentar impacto. |
| Idade dominar decisoes | Usar faixas etarias, nao idade bruta. |
| Importancia de arvore favorecer alta cardinalidade | Agregar por variavel original e comparar com metodos estatisticos. |
| Ranking tecnico conflitar com criterio etico | Registrar conflito e priorizar conjunto balanceado se perda de performance for aceitavel. |

## Implementacao Planejada

Quando autorizada, a implementacao devera:

1. carregar artefatos revisados da Fase 2;
2. construir tabela de mapeamento feature -> variavel original -> grupo etico;
3. calcular metricas de frequencia, variancia e raridade;
4. calcular scores estatisticos;
5. treinar modelo preliminar de arvores para importancia;
6. agregar rankings por feature, variavel original e grupo etico;
7. gerar arquivos de conjuntos candidatos;
8. salvar graficos;
9. escrever `docs/FASE3_SELECAO_ATRIBUTOS.md`.

## Perguntas Que Podem Reabrir Decisao

- Se `regiao_reside` aparecer muito importante, ela sera aceita no balanceado ou exigira ablacoe antes?
- Se `mora_onde_nasceu` aparecer muito importante, sera interpretada como estabilidade ou como proxy de origem?
- Se remover toda geografia reduzir muito a performance, qual limite etico sera adotado?
- Se o conjunto balanceado perder desempenho relevante, mas o ganho vier de proxies fortes, o projeto priorizara competicao ou criterio etico?

As respostas iniciais favorecem equilibrio: performance importa, mas variaveis sensiveis nao podem ser determinantes para a decisao.
