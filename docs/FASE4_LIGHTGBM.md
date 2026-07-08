# Fase 4 - LightGBM

## Objetivo

Treinar o baseline de boosting com LightGBM usando a mesma validacao cruzada estratificada em 5 blocos dos modelos anteriores. Cada registro e testado exatamente uma vez nas predicoes out-of-fold.

## Entradas

- `artifacts/fase2_revisao/X_treino_balanceado.npz`
- `artifacts/fase2_revisao/y_treino.csv`
- `artifacts/fase3/features_balanceadas.csv`
- `artifacts/fase2_revisao/feature_metadata.csv`
- `artifacts/fase3/variaveis_auditoria_referencia.csv`

## Configuracao

- Modelo: `LGBMClassifier`
- `n_estimators=1000`
- `learning_rate=0.05`
- `num_leaves=31`
- `min_child_samples=40`
- `subsample=0.85`
- `colsample_bytree=0.85`
- `reg_alpha=0.1`
- `reg_lambda=1.0`
- Early stopping: 50 rounds
- Folds: `5`
- `random_state=42`
- Conjunto usado: `balanceado`

Variaveis sensiveis diretas nao entram no modelo. Elas foram usadas apenas para auditoria posterior das predicoes.

## Resultado Geral

Acuracia media: `0.5882`  
Desvio padrao da acuracia: `0.010644`  
Melhor iteracao media: `100.6`

### Metricas por Fold

| experimento | fold | train_size | test_size | best_iteration | accuracy | precision | recall | f1 | roc_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanceado | 1 | 16000 | 4000 | 132 | 0.5895 | 0.58181 | 0.6365 | 0.607927 | 0.635587 | 1085 | 915 | 727 | 1273 |
| balanceado | 2 | 16000 | 4000 | 113 | 0.5975 | 0.590867 | 0.634 | 0.611674 | 0.649219 | 1122 | 878 | 732 | 1268 |
| balanceado | 3 | 16000 | 4000 | 67 | 0.57325 | 0.56614 | 0.627 | 0.595018 | 0.606571 | 1039 | 961 | 746 | 1254 |
| balanceado | 4 | 16000 | 4000 | 115 | 0.5985 | 0.592142 | 0.633 | 0.61189 | 0.634129 | 1128 | 872 | 734 | 1266 |
| balanceado | 5 | 16000 | 4000 | 76 | 0.58225 | 0.573405 | 0.6425 | 0.605989 | 0.614187 | 1044 | 956 | 715 | 1285 |

### Resumo das Metricas

| experimento | metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- |
| balanceado | accuracy | 0.5882 | 0.010644 | 0.57325 | 0.5985 |
| balanceado | precision | 0.580873 | 0.011187 | 0.56614 | 0.592142 |
| balanceado | recall | 0.6346 | 0.005628 | 0.627 | 0.6425 |
| balanceado | f1 | 0.6065 | 0.006891 | 0.595018 | 0.61189 |
| balanceado | roc_auc | 0.627939 | 0.017287 | 0.606571 | 0.649219 |

## Matriz de Confusao Agregada

| Real \ Predito | Bom pagador | Inadimplente |
| --- | --- | --- |
| Bom pagador | 5418 | 4582 |
| Inadimplente | 3654 | 6346 |

## Importancias

As importancias sao medias das importancias aprendidas nos 5 folds. Elas indicam uso pelo modelo, nao causalidade.

### Top 20 Features por Importancia

| feature | importancia_media_cv | variavel_original | grupo_etico | asterisco_performance |
| --- | --- | --- | --- | --- |
| numeric__renda_mensal_regular | 569.0 | renda_mensal_regular | socioeconomica | False |
| numeric__meses_na_residencia | 301.4 | meses_na_residencia | perfil_residencial_familiar | False |
| numeric__qtde_dependentes | 124.2 | qtde_dependentes | perfil_residencial_familiar | False |
| categorical__possui_telefone_residencial_N | 86.4 | possui_telefone_residencial | operacional | False |
| numeric__renda_mensal_regular_log1p | 80.2 | renda_mensal_regular | socioeconomica | False |
| categorical__regiao_reside_Nordeste | 58.6 | regiao_reside | geografia_agregada | True |
| categorical__estado_civil_2 | 58.2 | estado_civil | perfil_residencial_familiar | False |
| categorical__dia_vencimento_10 | 54.8 | dia_vencimento | operacional | False |
| categorical__regiao_reside_Sul | 51.6 | regiao_reside | geografia_agregada | True |
| categorical__estado_civil_1 | 47.4 | estado_civil | perfil_residencial_familiar | False |
| categorical__faixa_etaria_55-64 | 47.4 | faixa_etaria | idade_controlada | True |
| numeric__valor_patrimonio_pessoal | 47.0 | valor_patrimonio_pessoal | socioeconomica | False |
| numeric__meses_na_residencia_log1p | 46.2 | meses_na_residencia | perfil_residencial_familiar | False |
| categorical__faixa_etaria_25-34 | 45.6 | faixa_etaria | idade_controlada | True |
| categorical__dia_vencimento_25 | 45.4 | dia_vencimento | operacional | False |
| numeric__renda_extra | 45.2 | renda_extra | socioeconomica | False |
| categorical__faixa_etaria_18-24 | 43.4 | faixa_etaria | idade_controlada | True |
| categorical__faixa_etaria_65+ | 43.2 | faixa_etaria | idade_controlada | True |
| categorical__vinculo_formal_com_empresa_N | 43.0 | vinculo_formal_com_empresa | socioeconomica | False |
| categorical__faixa_etaria_45-54 | 42.8 | faixa_etaria | idade_controlada | True |

### Top 15 Variaveis Originais

| variavel_original | grupo_etico | asterisco_performance | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- | --- |
| renda_mensal_regular | socioeconomica | False | 3 | 649.8 | 216.6 |
| meses_na_residencia | perfil_residencial_familiar | False | 3 | 347.79999999999995 | 115.93333333333332 |
| faixa_etaria | idade_controlada | True | 7 | 249.2 | 35.6 |
| dia_vencimento | operacional | False | 6 | 193.0 | 32.166666666666664 |
| regiao_reside | geografia_agregada | True | 5 | 175.0 | 35.0 |
| qtde_dependentes | perfil_residencial_familiar | False | 3 | 144.6 | 48.199999999999996 |
| estado_civil | perfil_residencial_familiar | False | 8 | 140.2 | 17.525 |
| ocupacao | socioeconomica | False | 7 | 137.79999999999998 | 19.685714285714283 |
| profissao | socioeconomica | False | 19 | 120.2 | 6.326315789473685 |
| tipo_residencia | perfil_residencial_familiar | False | 7 | 104.0 | 14.857142857142858 |
| possui_telefone_residencial | operacional | False | 2 | 103.2 | 51.6 |
| forma_envio_solicitacao | operacional | False | 3 | 74.8 | 24.933333333333334 |
| profissao_companheiro | socioeconomica | False | 15 | 65.0 | 4.333333333333333 |
| produto_solicitado | operacional | False | 3 | 61.0 | 20.333333333333332 |
| renda_extra | socioeconomica | False | 3 | 52.6 | 17.533333333333335 |

### Importancia por Grupo Etico

| grupo_etico | asterisco_performance | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- |
| socioeconomica | False | 66 | 1209.2 | 18.32121212121212 |
| perfil_residencial_familiar | False | 21 | 736.6 | 35.076190476190476 |
| operacional | False | 30 | 559.4 | 18.646666666666665 |
| idade_controlada | True | 7 | 249.2 | 35.6 |
| geografia_agregada | True | 5 | 175.0 | 35.0 |
| estabilidade_mobilidade | True | 5 | 88.6 | 17.72 |

### Features com Asterisco entre as maiores importancias

| feature | importancia_media_cv | variavel_original | grupo_etico |
| --- | --- | --- | --- |
| categorical__regiao_reside_Nordeste | 58.6 | regiao_reside | geografia_agregada |
| categorical__regiao_reside_Sul | 51.6 | regiao_reside | geografia_agregada |
| categorical__faixa_etaria_55-64 | 47.4 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_25-34 | 45.6 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_18-24 | 43.4 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_65+ | 43.2 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_45-54 | 42.8 | faixa_etaria | idade_controlada |
| categorical__mora_onde_nasceu_nao | 32.8 | mora_onde_nasceu | estabilidade_mobilidade |
| categorical__faixa_etaria_35-44 | 26.8 | faixa_etaria | idade_controlada |
| categorical__regiao_reside_Norte | 26.4 | regiao_reside | geografia_agregada |
| categorical__trabalha_onde_reside_sem_info | 24.8 | trabalha_onde_reside | estabilidade_mobilidade |
| categorical__regiao_reside_Sudeste | 23.0 | regiao_reside | geografia_agregada |
| categorical__trabalha_onde_reside_sim | 20.8 | trabalha_onde_reside | estabilidade_mobilidade |
| categorical__regiao_reside_Centro-Oeste | 15.4 | regiao_reside | geografia_agregada |
| categorical__mora_onde_nasceu_sim | 6.6 | mora_onde_nasceu | estabilidade_mobilidade |

## Auditoria por Grupo

A auditoria cruza as predicoes out-of-fold com variaveis sensiveis/proxy mantidas fora do treinamento.

### Maiores diferencas absolutas de acuracia em relacao a media global

| variavel_auditoria | grupo | n | accuracy | taxa_real_inadimplencia | taxa_prevista_inadimplencia | recall_inadimplente | falso_positivo_pct | falso_negativo_pct | gap_abs_accuracy_vs_global |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| faixa_etaria | 65+ | 1906 | 0.663694 | 0.417629 | 0.340504 | 0.505025 | 0.222523 | 0.494975 | 0.07549400000000006 |
| estado_onde_nasceu | MS | 199 | 0.517588 | 0.562814 | 0.613065 | 0.616071 | 0.609195 | 0.383929 | 0.0706119999999999 |
| estado_onde_nasceu | MT | 375 | 0.525333 | 0.501333 | 0.634667 | 0.659574 | 0.609626 | 0.340426 | 0.0628669999999999 |
| faixa_etaria | 55-64 | 2303 | 0.641772 | 0.384281 | 0.238819 | 0.344633 | 0.172779 | 0.655367 | 0.053572000000000064 |
| estado_onde_nasceu | AM | 147 | 0.537415 | 0.510204 | 0.52381 | 0.56 | 0.486111 | 0.44 | 0.05078499999999997 |
| estado_onde_nasceu | RS | 1919 | 0.633663 | 0.45753 | 0.425743 | 0.56492 | 0.308357 | 0.43508 | 0.04546300000000003 |
| estado_onde_nasceu | PI | 284 | 0.545775 | 0.535211 | 0.580986 | 0.618421 | 0.537879 | 0.381579 | 0.042424999999999935 |
| estado_onde_nasceu | RO | 53 | 0.54717 | 0.566038 | 0.603774 | 0.633333 | 0.565217 | 0.366667 | 0.0410299999999999 |
| regiao_reside | Sul | 2851 | 0.62785 | 0.449667 | 0.426166 | 0.560062 | 0.316762 | 0.439938 | 0.039650000000000074 |
| estado_onde_nasceu | SC | 271 | 0.627306 | 0.394834 | 0.435424 | 0.579439 | 0.341463 | 0.420561 | 0.039106000000000085 |
| faixa_etaria | 25-34 | 4765 | 0.549843 | 0.556558 | 0.780063 | 0.79638 | 0.759584 | 0.20362 | 0.038356999999999974 |
| regiao_reside | Norte | 1573 | 0.554355 | 0.483153 | 0.524476 | 0.581579 | 0.471095 | 0.418421 | 0.0338449999999999 |
| nacionalidade | 0 | 808 | 0.558168 | 0.498762 | 0.465347 | 0.523573 | 0.407407 | 0.476427 | 0.030031999999999948 |
| estado_onde_nasceu |   | 822 | 0.558394 | 0.495134 | 0.462287 | 0.520885 | 0.404819 | 0.479115 | 0.029806 |
| estado_onde_nasceu | CE | 1910 | 0.558639 | 0.504712 | 0.580628 | 0.637967 | 0.522199 | 0.362033 | 0.02956099999999995 |

## Graficos

- `graficos/fase4/lightgbm/matriz_confusao.png`
- `graficos/fase4/lightgbm/top_importancias.png`
- `graficos/fase4/lightgbm/acuracia_por_fold.png`

## Encaminhamento

- Este baseline testa boosting, que costuma ser mais forte em dados tabulares.
- O experimento sem geografia nao foi executado neste script, conforme decisao atual.
- `faixa_etaria`, `regiao_reside`, `mora_onde_nasceu` e `trabalha_onde_reside` continuam com asterisco de performance e devem ser reavaliadas em ablacoe/refining.
