# Revisao das Fases Anteriores Antes de Modelos Mais Robustos

## Objetivo

Antes de avancar para estrategias mais fortes, como XGBoost, LightGBM ou otimizacao de hiperparametros, faremos uma revisao diagnostica curta para entender por que regressao logistica e Random Forest ficaram praticamente empatadas em torno de 58,6% de acuracia.

Esta revisao nao significa refazer o projeto. Ela serve para separar tres possibilidades:

1. o problema realmente tem pouco sinal preditivo nos dados disponiveis;
2. o pre-processamento ou a selecao etica removeu informacoes muito preditivas;
3. existe algum bug, desalinhamento ou decisao tecnica limitando artificialmente os modelos.

## Motivacao

Resultados atuais da Fase 4:

| Modelo | Acuracia media | Desvio padrao | ROC AUC |
| --- | --- | --- | --- |
| Regressao Logistica | 0.58570 | 0.011695 | 0.618931 |
| Random Forest | 0.58585 | 0.009571 | 0.622035 |

A diferenca de acuracia entre os dois modelos foi de apenas 0,00015. Isso e praticamente empate.

Leitura:

- o pipeline aprende sinal real acima do acaso;
- o resultado ainda e fraco para modelo final;
- Random Forest nao encontrou ganho relevante sobre regressao logistica;
- antes de usar modelos mais poderosos, precisamos saber se o gargalo esta nos dados, nas features, no modelo ou nas restricoes eticas.

## Principio da Revisao

Esta revisao deve ser diagnostica, nao uma corrida por performance.

Regras:

- variaveis sensiveis diretas continuam fora de qualquer modelo candidato final;
- experimentos com variaveis sensiveis ou proxies fortes, se feitos, devem ser marcados como diagnosticos e nao elegiveis para modelo final;
- qualquer ganho vindo de variavel sensivel/proxy deve ser tratado como alerta, nao como solucao automatica;
- nenhuma decisao etica sera revertida sem justificativa explicita.

## Etapa 1 - Sanidade Tecnica do Pipeline

Verificar:

- `X` e `y` continuam alinhados por linha;
- `predicoes_oof.csv` tem 20.000 linhas e cada `row_index` aparece uma vez;
- cada fold tem 4.000 registros de teste;
- distribuicao do alvo em cada fold esta balanceada;
- features usadas nos modelos batem com `features_balanceadas.csv`;
- variaveis sensiveis diretas nao aparecem em `feature_metadata.csv` como features de treino;
- nao ha `NaN`, infinitos ou colunas constantes na matriz revisada;
- probabilidades preditas nao estao degeneradas em faixa estreita demais.

Entregavel esperado:

- tabela `artifacts/revisao_fase4/sanidade_pipeline.csv`;
- breve secao em `docs/REVISAO_FASES_ANTERIORES_DA4_RESULTADOS.md`.

## Etapa 2 - Comparar Conjuntos de Features Ja Disponiveis

Usar o mesmo modelo simples em diferentes conjuntos para medir impacto das decisoes de features.

Comparar:

| Conjunto | Fonte | Objetivo |
| --- | --- | --- |
| Balanceado | `artifacts/fase3/features_balanceadas.csv` | Referencia atual. |
| Sem geografia | `artifacts/fase3/features_sem_sensiveis_sem_geografia.csv` | Medir dependencia de `regiao_reside` e estabilidade/mobilidade. |
| Matriz original da Fase 2 | `artifacts/fase2/X_treino_processado.npz` | Diagnostico de teto tecnico com features antigas. Nao e candidato final. |

Modelos sugeridos para esta comparacao:

- regressao logistica, por ser baseline linear;
- Random Forest ou ExtraTrees, por capturar alguma nao linearidade.

O objetivo nao e escolher modelo final, e medir:

- quanto perdemos ao remover geografia granular;
- quanto ganhamos ou perdemos ao usar features eticamente balanceadas;
- se a matriz antiga tinha muito mais sinal bruto.

Interpretacao:

- se a matriz antiga tambem ficar perto de 58-60%, o problema provavelmente tem sinal limitado ou precisa de boosting/feature engineering;
- se a matriz antiga subir muito, a revisao etica removeu features preditivas fortes, e precisaremos decidir como equilibrar etica e performance;
- se `sem_geografia` empatar com `balanceado`, podemos remover geografia agregada sem custo relevante;
- se `sem_geografia` cair muito, `regiao_reside` e estabilidade/mobilidade precisam de ablacoe cuidadosa.

## Etapa 3 - Avaliar Asteriscos de Performance

Usar os artefatos atuais para olhar especificamente:

- `faixa_etaria`;
- `regiao_reside`;
- `mora_onde_nasceu`;
- `trabalha_onde_reside`.

Perguntas:

- essas variaveis aparecem entre as mais importantes nos dois modelos?
- a retirada delas derruba acuracia?
- elas aumentam desigualdade de erro em grupos sensiveis?
- elas explicam performance ou apenas capturam proxy problemático?

Experimentos planejados:

| Experimento | Remove | Objetivo |
| --- | --- | --- |
| sem faixa etaria | `faixa_etaria` | Medir dependencia de idade. |
| sem regiao | `regiao_reside` | Medir dependencia de geografia agregada. |
| sem estabilidade | `mora_onde_nasceu`, `trabalha_onde_reside` | Medir dependencia das flags derivadas. |
| sem todos asteriscos | todos acima | Ver performance sem variaveis marcadas. |

Esses experimentos nao precisam ser definitivos agora. Eles servem para direcionar a Fase 4 seguinte.

## Etapa 4 - Auditar Erros Por Grupos

Usar `variaveis_auditoria_referencia.csv` e as predicoes out-of-fold ja geradas para comparar:

- erro por `sexo`;
- erro por `nacionalidade`;
- erro por `estado_onde_nasceu`;
- erro por `faixa_etaria`;
- erro por `regiao_reside`;
- erro por `mora_onde_nasceu`;
- erro por `trabalha_onde_reside`.

Metricas por grupo:

- quantidade de registros;
- taxa real de inadimplencia;
- taxa prevista de inadimplencia;
- acuracia;
- recall para inadimplente;
- falso positivo;
- falso negativo.

Objetivo:

- identificar grupos onde o modelo erra muito mais;
- verificar se o ganho de performance vem acompanhado de comportamento desigual;
- levantar alertas antes de avançar para modelos mais fortes.

## Etapa 5 - Revisar Features Raras e Possivel Ruido

A Fase 3 detectou 44 features muito raras.

Verificar:

- se features raras aparecem entre coeficientes/importancias altas;
- se elas pertencem a profissao, residencia, estado civil ou flags;
- se remover features muito raras estabiliza os folds;
- se alguma categoria rara pode estar gerando overfitting.

Possiveis estrategias:

- manter como esta se nao houver impacto;
- remover features com presenca menor que 1%;
- agrupar categorias raras em `OUTROS` em uma futura revisao do pre-processamento;
- usar regularizacao/modelos robustos que reduzam impacto dessas categorias.

## Etapa 6 - Checar Interpretacao do Alvo e Baseline

Confirmar:

- `inadimplente = 1` significa inadimplente;
- `inadimplente = 0` significa bom pagador;
- as metricas estao interpretando classe positiva como inadimplente;
- nao existe inversao acidental de alvo;
- a base esta realmente balanceada em todos os folds.

Tambem registrar baseline:

- baseline ingenuo: 50%;
- regressao logistica: 58,57%;
- Random Forest: 58,585%.

## Etapa 7 - Decisao Antes de Modelos Robustos

Depois da revisao, tomar uma das decisoes:

### Caminho A - Seguir para boosting sem mexer no passado

Escolher se:

- nao houver bug;
- matriz antiga nao for muito melhor;
- a queda sem geografia for pequena;
- a auditoria nao mostrar problema grave novo.

Proximo passo:

- LightGBM ou XGBoost baseline com os mesmos 5 folds.

### Caminho B - Ajustar Fase 2.1 antes de seguir

Escolher se:

- features raras causarem instabilidade;
- `sem_geografia` performar igual ao balanceado;
- `mora_onde_nasceu` ou `regiao_reside` parecerem proxies fortes demais;
- alguma transformacao simples puder melhorar qualidade sem violar decisoes eticas.

Possiveis ajustes:

- remover asteriscos do conjunto principal;
- agrupar categorias raras;
- revisar flags de estabilidade;
- simplificar features redundantes.

### Caminho C - Fazer experimento diagnostico de teto tecnico

Escolher se:

- matriz antiga da Fase 2 performar muito melhor;
- houver suspeita de que a revisao etica removeu grande parte do sinal;
- precisarmos quantificar o custo de etica vs performance.

Importante:

- esse caminho e diagnostico;
- variaveis sensiveis continuam nao elegiveis para modelo final sem pedido explicito e justificativa.

## Entregaveis Esperados

Quando implementada, esta revisao deve gerar:

- `src/revisao_fases_anteriores_da4.py`;
- `artifacts/revisao_fase4/sanidade_pipeline.csv`;
- `artifacts/revisao_fase4/comparacao_conjuntos.csv`;
- `artifacts/revisao_fase4/ablacao_asteriscos.csv`;
- `artifacts/revisao_fase4/auditoria_comparativa.csv`;
- `docs/REVISAO_FASES_ANTERIORES_DA4_RESULTADOS.md`.

## Perguntas Que Esta Revisao Deve Responder

1. O pipeline atual esta tecnicamente correto?
2. A remocao de geografia granular reduziu muito a performance?
3. O conjunto balanceado e realmente pior, igual ou melhor que alternativas internas?
4. `faixa_etaria` e `regiao_reside` estao ajudando de forma defensavel?
5. `mora_onde_nasceu` e `trabalha_onde_reside` parecem estabilidade ou proxy?
6. Features raras estao atrapalhando?
7. Vale seguir para LightGBM/XGBoost agora ou ajustar o pre-processamento antes?

## Recomendacao Atual

Fazer esta revisao antes de continuar.

Ela deve ser curta e objetiva. Se nao encontrar bug ou diferenca grande entre conjuntos, seguimos para boosting. Se encontrar sinal claro de problema em features, corrigimos antes de gastar tempo com modelos mais robustos.

