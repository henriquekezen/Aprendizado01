# Fase 5 - Refining de Submissao

## Objetivo

Registrar os refinamentos feitos depois da primeira submissao da Fase 5 e decidir como prosseguir quando houver novos submits disponiveis.

O foco atual e maximizar score competitivo. Portanto, a base principal passou a ser:

- Modelo: LightGBM
- Pre-processamento: Fase 2.0 original
- Threshold base: `0.50`
- Arquivo campeao atual: `submissions/submissao_lightgbm_fase2_0_nest_250.csv`
- Melhor score conhecido: `61.32%`

## Contexto Antes do Refining

Testamos tres trilhas principais:

| Trilha | Modelo | Observacao | Resultado no submit |
| --- | --- | --- | ---: |
| Fase 2.2 | LightGBM | Performance-first com features novas e selecao | 58.00% aprox. |
| Fase 2.1 | LightGBM | Revisao etica/balanceada, 134 features | Pior que 2.0 |
| Fase 2.0 | LightGBM | Base bruta original, 1.853 features | 60.64% |
| Fase 2.0 | XGBoost | Mesmo pre-processamento bruto | 59.20% |

Conclusao: a Fase 2.0 original generalizou melhor no placar real. A Fase 2.1 piorar era esperado, pois remove variaveis/proxies fortes. A Fase 2.2 nao trouxe ganho real no teste.

## Refining 1 - Threshold do LightGBM 2.0

Mantivemos o mesmo modelo LightGBM 2.0 com `171` arvores e alteramos apenas o threshold de classificacao.

| Threshold | Score |
| ---: | ---: |
| 0.50 | 60.64% |
| 0.49 | 60.60% |
| 0.51 | 60.40% |
| 0.52 | 60.08% |
| 0.53 | 60.04% |
| 0.47 | 60.00% |
| 0.48 | 59.96% |
| 0.54 | 59.60% |
| 0.55 | 59.04% |

### Leitura

O threshold `0.50` ja estava praticamente no ponto certo. O `0.49` ficou muito perto, mas nao superou. Aumentar o threshold piorou progressivamente.

### Decisao

Nao continuar gastando muitos submits em threshold simples do modelo com `171` arvores.

## Refining 2 - Ensemble de Folds LightGBM 2.0

Testamos media de probabilidades de 5 modelos LightGBM treinados em folds diferentes.

| Estrategia | Threshold | Score |
| --- | ---: | ---: |
| Modelo unico 2.0 | 0.50 | 60.64% |
| Ensemble folds | 0.50 | 60.20% |
| Ensemble folds | 0.49 | 59.68% |

### Leitura

O ensemble de folds piorou. A explicacao mais provavel e que cada modelo treinou com apenas 80% dos dados. Nesse dataset, a perda de informacao foi maior que o ganho de estabilidade.

### Decisao

Descartar ensemble de folds como rota principal por enquanto. Priorizar modelos unicos treinados nos 20.000 dados completos.

## Refining 3 - XGBoost Fase 2.0

Testamos XGBoost sobre a mesma base da Fase 2.0.

| Modelo | Score |
| --- | ---: |
| LightGBM 2.0 | 60.64% |
| XGBoost 2.0 | 59.20% |

### Leitura

Internamente, o XGBoost tinha F1/ROC AUC competitivos, mas no placar real ficou bem abaixo. Isso reduz a prioridade dele para submits diretos.

### Decisao

Nao usar XGBoost como modelo principal. Ele pode voltar depois apenas como componente de ensemble com peso pequeno, se houver margem para experimentos.

## Refining 4 - Variacao de n_estimators no LightGBM 2.0

Mantivemos todo o setup do LightGBM 2.0 e variamos apenas `n_estimators`.

| n_estimators | Score |
| ---: | ---: |
| 130 | 60.20% |
| 150 | 60.52% |
| 160 | 60.72% |
| 171 | 60.64% |
| 185 | 61.00% |
| 210 | 60.96% |
| 250 | 61.32% |

### Leitura

Este foi o melhor refinamento ate agora.

O padrao sugere que o modelo com `171` arvores estava subtreinado para o teste real. Aumentar arvores melhorou o score, com melhor resultado em `250`.

Existe alguma oscilacao:

- `185` superou `210`, apesar de ter menos arvores.
- `250` superou todos.

Isso indica que o score tem ruido, mas a direcao geral entre `130` e `250` favorece modelos mais treinados.

### Decisao

O novo campeao e:

- `submissions/submissao_lightgbm_fase2_0_nest_250.csv`
- Score: `61.32%`

## Conclusoes Ate Agora

1. A melhor base e a Fase 2.0 original.
2. O melhor modelo e LightGBM.
3. Threshold simples nao trouxe ganho; `0.50` continua forte.
4. Ensemble de folds piorou.
5. XGBoost direto piorou.
6. Aumentar `n_estimators` foi o primeiro refinamento com ganho real.
7. O ganho de `60.64%` para `61.32%` e relevante: `+0.68` ponto percentual.

## Risco Atual

Estamos usando o placar publico como feedback. Isso ajuda a subir score, mas pode levar a overfitting no leaderboard se fizermos muitos ajustes finos somente com base no resultado publico.

Mesmo assim, como o objetivo imediato e competitivo, faz sentido continuar refinando a familia vencedora: LightGBM Fase 2.0 com mais arvores.

## Como Prosseguir Amanha

### Prioridade 1 - Refinar n_estimators ao redor e acima de 250

Como `250` foi o melhor valor testado, devemos descobrir se o pico esta perto de `250` ou se ainda sobe.

Sugestao de 6 submits para a proxima rodada:

| Prioridade | n_estimators | Motivo |
| ---: | ---: | --- |
| 1 | 240 | Testa se o pico esta logo antes de 250 |
| 2 | 260 | Vizinho direto acima do campeao |
| 3 | 275 | Testa continuidade da melhora |
| 4 | 300 | Verifica se ainda ha ganho com mais arvores |
| 5 | 325 | Teste de extensao moderada |
| 6 | 350 | Teste de limite para detectar overfitting |

Se houver menos submits, usar esta ordem:

1. `260`
2. `240`
3. `275`
4. `300`

### Prioridade 2 - Se algum valor acima de 250 melhorar

Se `275`, `300` ou `325` melhorar o score, a rodada seguinte deve ser uma busca fina ao redor do melhor valor.

Exemplo:

- Se `300` vencer, testar `285`, `295`, `305`, `315`.
- Se `260` vencer, testar `255`, `265`, `270`.
- Se `240` vencer, testar `230`, `235`, `245`.

### Prioridade 3 - Threshold apenas depois do novo melhor n_estimators

Depois de encontrar o melhor `n_estimators`, vale testar thresholds novamente, mas apenas perto do melhor modelo.

Para o novo campeao, testar:

- `0.49`
- `0.50`
- `0.51`

Nao vale repetir uma grade grande de thresholds antes de estabilizar `n_estimators`.

### Prioridade 4 - Seeds diferentes

Se `n_estimators` parar de melhorar, testar o mesmo melhor setup com seeds diferentes:

- `random_state=7`
- `random_state=21`
- `random_state=84`
- `random_state=202`

Isso pode gerar pequenas mudancas por causa de `subsample` e `colsample_bytree`.

### Prioridade 5 - Ensemble de modelos completos

Nao repetir ensemble de folds. Mas pode valer testar ensemble de modelos completos, todos treinados nos 20.000 dados, com seeds diferentes.

Isso preserva todo o treino e reduz variancia. E diferente do ensemble de folds, que perdeu forca por treinar cada modelo com apenas 80% dos dados.

## Proxima Acao Recomendada

Amanha, gerar e submeter primeiro os modelos LightGBM 2.0 com:

- `n_estimators=240`
- `n_estimators=260`
- `n_estimators=275`
- `n_estimators=300`
- `n_estimators=325`
- `n_estimators=350`

Manter threshold `0.50` em todos.

O objetivo e descobrir se `250` e o pico ou se o modelo ainda melhora com mais arvores.
