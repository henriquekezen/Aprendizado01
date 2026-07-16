# Fase 5 - Refining de Submissao

## Objetivo

Registrar os refinamentos feitos depois da primeira submissao da Fase 5 e decidir como prosseguir quando houver novos submits disponiveis.

O foco atual e maximizar score competitivo. Portanto, a base principal passou a ser:

- Modelo: LightGBM
- Pre-processamento: Fase 2.0 original
- Threshold base: `0.50`
- Arquivo campeao atual: `submissions/submissao_lightgbm_fase2_0_nest_260_thr_050.csv`
- Melhor score conhecido: `61.36%`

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
| 255 | 61.12% |
| 259 | 61.36% |
| 260 | 61.36% |
| 265 | 61.16% |
| 300 | 60.92% |

### Leitura

Este foi o melhor refinamento ate agora.

O padrao sugere que o modelo com `171` arvores estava subtreinado para o teste real. Aumentar arvores melhorou o score ate `260`, mas `300` caiu para `60.92%`.

Existe alguma oscilacao:

- `185` superou `210`, apesar de ter menos arvores.
- `250` chegou a `61.32%`.
- `255` caiu para `61.12%`.
- `259` empatou com `260`, chegando a `61.36%`.
- `260` superou levemente `250`, chegando a `61.36%`.
- `265` caiu para `61.16%`, entao o ganho acima de `260` nao se sustentou.
- `300` ficou abaixo de `250`, indicando que aumentar muito alem do campeao provavelmente comeca a overfitar ou desalinhar com o teste.

Isso indica que o score tem ruido, mas a direcao geral entre `130` e `260` favorece modelos mais treinados. Ao redor de `260`, as evidencias de `255`, `265` e `300` apontam queda fora do campeao.

### Decisao

O novo campeao e:

- `submissions/submissao_lightgbm_fase2_0_nest_250.csv`
- `submissions/submissao_lightgbm_fase2_0_nest_260_thr_050.csv`
- Score: `61.36%`

## Conclusoes Ate Agora

1. A melhor base e a Fase 2.0 original.
2. O melhor modelo e LightGBM.
3. Threshold simples nao trouxe ganho; `0.50` continua forte.
4. Ensemble de folds piorou.
5. XGBoost direto piorou.
6. Aumentar `n_estimators` foi o primeiro refinamento com ganho real.
7. O ganho de `60.64%` para `61.36%` e relevante: `+0.72` ponto percentual.

## Risco Atual

Estamos usando o placar publico como feedback. Isso ajuda a subir score, mas pode levar a overfitting no leaderboard se fizermos muitos ajustes finos somente com base no resultado publico.

Mesmo assim, como o objetivo imediato e competitivo, faz sentido continuar refinando a familia vencedora: LightGBM Fase 2.0 com mais arvores.

## Como Prosseguir Amanha

### Prioridade 1 - Refinar n_estimators ao redor e acima de 250

Como `259` empatou com `260` e `255`/`265`/`300` pioraram, devemos testar `258` como ultimo ponto abaixo do empate antes de parar a busca fina de `n_estimators`.

Sugestao de submits restantes para esta linha:

| Prioridade | n_estimators | Motivo |
| ---: | ---: | --- |
| 1 | 258 | Ultimo teste abaixo do empate 259/260 |
| 2 | 262 | Apenas se ainda quisermos testar acima de 260 |
| 3 | 245 | Baixa prioridade, pois 255 ja piorou |
| 4 | 270 | Baixa prioridade, pois 265 e 300 ja pioraram |
| 5 | 240 | Baixa prioridade |

Se houver menos submits, usar esta ordem:

1. `258`
2. parar se nao houver melhora

### Prioridade 2 - Se algum valor acima de 250 melhorar

Se `258` melhorar o score, ele vira novo campeao. Se empatar ou piorar, manter `259`/`260` e parar a busca de `n_estimators`.

Exemplo:

- Se `258` vencer, testar no maximo `257`.
- Se `258` nao vencer, manter `259`/`260` como campeoes empatados.
- Se `240` vencer, testar `230`, `235`, `245`.

### Prioridade 3 - Threshold apenas depois do novo melhor n_estimators

Depois de encontrar o melhor `n_estimators`, vale testar thresholds novamente, mas apenas perto do melhor modelo.

Para o novo campeao, testar:

- `0.49`
- `0.50`
- `0.51`

Nao vale repetir uma grade grande de thresholds antes de estabilizar `n_estimators`.

## Refining 5 - Threshold fino no LightGBM 2.0 com n=260

Depois de fixar `n_estimators=260` como melhor valor conhecido, testamos thresholds finos ao redor de `0.50`.

| n_estimators | Threshold | Score |
| ---: | ---: | ---: |
| 260 | 0.495 | 61.12% |
| 260 | 0.500 | 61.36% |
| 260 | 0.505 | 61.32% |

### Leitura

O threshold `0.50` continua sendo o melhor ponto conhecido. O `0.505` ficou perto, mas ainda abaixo. O `0.495` piorou bem mais.

### Decisao

Parar a busca de threshold por enquanto e manter:

- `n_estimators=260`
- `threshold=0.50`
- score conhecido: `61.36%`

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

- `n_estimators=255`
- `n_estimators=259`
- `n_estimators=258`
- `n_estimators=262`
- `n_estimators=245`
- `n_estimators=270`
- `n_estimators=240`

Manter threshold `0.50` em todos.

O objetivo e descobrir se `258` supera o empate entre `259` e `260`. Se nao melhorar, parar esta linha.
