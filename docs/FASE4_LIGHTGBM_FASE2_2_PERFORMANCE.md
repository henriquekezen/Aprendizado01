# Fase 4 - LightGBM com Fase 2.2 Performance First

## Objetivo

Testar LightGBM usando a matriz criada na Fase 2.2. Este experimento mede se a engenharia de atributos performance-first melhora a trilha competitiva baseada na Fase 2.0.

## Entradas

- `artifacts/fase2_2_performance/X_treino_performance.npz`
- `artifacts/fase2_2_performance/y_treino.csv`
- `artifacts/fase2_2_performance/features_performance.csv`
- `artifacts/fase2_2_performance/feature_metadata.csv`

## Configuracao

- Modelo: `LGBMClassifier`
- `n_estimators=1000`
- `learning_rate=0.05`
- `num_leaves=31`
- Early stopping: 50 rounds
- Folds: `5`
- `random_state=42`
- Conjunto usado: `fase2_2_performance_first`
- Variante principal: `original_plus_engineered_core`

## Resultado Geral

Acuracia media: `0.60475`  
Desvio padrao da acuracia: `0.011197`  
Melhor iteracao media: `148.8`

### Variantes Testadas

| variante | descricao | n_features | accuracy_media | accuracy_desvio | roc_auc_media | f1_media |
| --- | --- | --- | --- | --- | --- | --- |
| original_plus_engineered_core | Fase 2.0 + features engenheiradas de renda, contato, cartoes, contas e faltantes. | 1884 | 0.60475 | 0.011197 | 0.643818 | 0.617899 |
| drop_engineered_age_geo | Todas as features, exceto derivadas novas de idade e geografia/estabilidade. | 1884 | 0.60475 | 0.011197 | 0.643818 | 0.617899 |
| drop_contact_bins | Todas as features, exceto bins redundantes de telefone/email. | 1897 | 0.60445 | 0.011447 | 0.642875 | 0.617195 |
| original_only_inside_2_2 | Somente features equivalentes a Fase 2.0 dentro da matriz 2.2. | 1853 | 0.604 | 0.01428 | 0.645096 | 0.617 |
| all_fase2_2 | Todas as features da Fase 2.2. | 1900 | 0.60225 | 0.012748 | 0.642884 | 0.614633 |
| drop_engineered_logs_flags | Todas as features, exceto log1p/flags p99 das features engenheiradas. | 1889 | 0.6017 | 0.013601 | 0.643299 | 0.614636 |

### Comparacao Contra LightGBM Fase 2.0

| metrica | fase2_2_media | fase2_2_desvio | fase2_0_media | fase2_0_desvio | delta_pontos_percentuais |
| --- | --- | --- | --- | --- | --- |
| accuracy | 0.60475 | 0.011197 | 0.604 | 0.01428 | 0.075 |
| precision | 0.598073 | 0.011037 | 0.597437 | 0.013593 | 0.064 |
| recall | 0.6393 | 0.017736 | 0.6382 | 0.023088 | 0.11 |
| f1 | 0.617899 | 0.011499 | 0.617 | 0.01525 | 0.09 |
| roc_auc | 0.643818 | 0.01348 | 0.645096 | 0.016686 | -0.128 |

### Metricas por Fold

| experimento | variante | fold | train_size | test_size | best_iteration | accuracy | precision | recall | f1 | roc_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fase2_2_performance_first | original_plus_engineered_core | 1 | 16000 | 4000 | 201 | 0.62025 | 0.610069 | 0.6665 | 0.637037 | 0.660638 | 1148 | 852 | 667 | 1333 |
| fase2_2_performance_first | original_plus_engineered_core | 2 | 16000 | 4000 | 182 | 0.612 | 0.607796 | 0.6315 | 0.619421 | 0.653368 | 1185 | 815 | 737 | 1263 |
| fase2_2_performance_first | original_plus_engineered_core | 3 | 16000 | 4000 | 156 | 0.594 | 0.586876 | 0.635 | 0.60999 | 0.630403 | 1106 | 894 | 730 | 1270 |
| fase2_2_performance_first | original_plus_engineered_core | 4 | 16000 | 4000 | 106 | 0.602 | 0.598646 | 0.619 | 0.608653 | 0.644003 | 1170 | 830 | 762 | 1238 |
| fase2_2_performance_first | original_plus_engineered_core | 5 | 16000 | 4000 | 99 | 0.5955 | 0.586976 | 0.6445 | 0.614395 | 0.630677 | 1093 | 907 | 711 | 1289 |

### Resumo das Metricas

| experimento | variante | metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- | --- |
| fase2_2_performance_first | original_plus_engineered_core | accuracy | 0.60475 | 0.011197 | 0.594 | 0.62025 |
| fase2_2_performance_first | original_plus_engineered_core | precision | 0.598073 | 0.011037 | 0.586876 | 0.610069 |
| fase2_2_performance_first | original_plus_engineered_core | recall | 0.6393 | 0.017736 | 0.619 | 0.6665 |
| fase2_2_performance_first | original_plus_engineered_core | f1 | 0.617899 | 0.011499 | 0.608653 | 0.637037 |
| fase2_2_performance_first | original_plus_engineered_core | roc_auc | 0.643818 | 0.01348 | 0.630403 | 0.660638 |

## Matriz de Confusao Agregada

| Real \ Predito | Bom pagador | Inadimplente |
| --- | --- | --- |
| Bom pagador | 5702 | 4298 |
| Inadimplente | 3607 | 6393 |

## Importancias

### Top 20 Features por Importancia

| feature | importancia_media_cv | variavel_base | origem | grupo_risco_performance |
| --- | --- | --- | --- | --- |
| numeric__idade | 359.2 | idade | original_fase2_0 | idade_bruta |
| numeric__renda_por_dependente | 330.2 | renda_por_dependente | engenheirada_fase2_2 | demais_variaveis |
| numeric__tempo_residencia_por_idade | 290.8 | tempo_residencia_por_idade | engenheirada_fase2_2 | demais_variaveis |
| numeric__renda_por_idade | 287.0 | renda_por_idade | engenheirada_fase2_2 | demais_variaveis |
| numeric__renda_mensal_regular | 224.4 | renda_mensal_regular | original_fase2_0 | demais_variaveis |
| numeric__renda_total | 177.2 | renda_total | engenheirada_fase2_2 | demais_variaveis |
| numeric__meses_na_residencia | 163.6 | meses_na_residencia | original_fase2_0 | demais_variaveis |
| numeric__qtde_dependentes | 61.0 | qtde_dependentes | original_fase2_0 | demais_variaveis |
| categorical__estado_civil_2 | 60.6 | estado_civil | original_fase2_0 | demais_variaveis |
| numeric__sem_telefone | 54.6 | sem_telefone | engenheirada_fase2_2 | demais_variaveis |
| categorical__dia_vencimento_25 | 52.2 | dia_vencimento | original_fase2_0 | demais_variaveis |
| numeric__score_contato | 52.0 | score_contato | engenheirada_fase2_2 | demais_variaveis |
| categorical__sexo_F | 50.6 | sexo | original_fase2_0 | sensivel_direta |
| numeric__renda_por_idade_log1p | 50.2 | renda_por_idade | engenheirada_fase2_2 | demais_variaveis |
| categorical__dia_vencimento_10 | 44.4 | dia_vencimento | original_fase2_0 | demais_variaveis |
| numeric__renda_por_dependente_log1p | 40.8 | renda_por_dependente | engenheirada_fase2_2 | demais_variaveis |
| categorical__estado_civil_1 | 39.6 | estado_civil | original_fase2_0 | demais_variaveis |
| categorical__tipo_residencia_2.0 | 38.8 | tipo_residencia | original_fase2_0 | demais_variaveis |
| categorical__vinculo_formal_com_empresa_N | 38.2 | vinculo_formal_com_empresa | original_fase2_0 | demais_variaveis |
| categorical__codigo_area_telefone_residencial_81 | 36.4 | codigo_area_telefone_residencial | original_fase2_0 | geografia_proxy |

### Top 15 Variaveis Base

| variavel_base | origem | grupo_risco_performance | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- | --- |
| renda_por_dependente | engenheirada_fase2_2 | demais_variaveis | 3 | 371.2 | 123.73333333333333 |
| idade | original_fase2_0 | idade_bruta | 2 | 360.59999999999997 | 180.29999999999998 |
| local_onde_reside | original_fase2_0 | geografia_granular | 743 | 360.0 | 0.4845222072678331 |
| renda_por_idade | engenheirada_fase2_2 | demais_variaveis | 3 | 337.2 | 112.39999999999999 |
| codigo_area_telefone_residencial | original_fase2_0 | geografia_proxy | 81 | 298.6 | 3.6864197530864202 |
| tempo_residencia_por_idade | engenheirada_fase2_2 | demais_variaveis | 1 | 290.8 | 290.8 |
| renda_mensal_regular | original_fase2_0 | demais_variaveis | 3 | 251.6 | 83.86666666666666 |
| renda_total | engenheirada_fase2_2 | demais_variaveis | 3 | 200.0 | 66.66666666666667 |
| meses_na_residencia | original_fase2_0 | demais_variaveis | 3 | 193.0 | 64.33333333333333 |
| dia_vencimento | original_fase2_0 | demais_variaveis | 6 | 178.0 | 29.666666666666668 |
| estado_onde_reside | original_fase2_0 | geografia | 27 | 169.0 | 6.2592592592592595 |
| estado_onde_nasceu | original_fase2_0 | sensivel_direta | 28 | 130.2 | 4.6499999999999995 |
| estado_civil | original_fase2_0 | demais_variaveis | 8 | 121.4 | 15.175 |
| profissao | original_fase2_0 | demais_variaveis | 19 | 88.8 | 4.673684210526315 |
| tipo_residencia | original_fase2_0 | demais_variaveis | 7 | 84.6 | 12.085714285714285 |

### Importancia por Grupo

| origem | grupo_risco_performance | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- |
| engenheirada_fase2_2 | demais_variaveis | 31 | 1444.4 | 46.593548387096774 |
| original_fase2_0 | demais_variaveis | 117 | 1433.6 | 12.252991452991452 |
| original_fase2_0 | geografia_proxy | 186 | 426.4 | 2.29247311827957 |
| original_fase2_0 | geografia_granular | 1486 | 413.6 | 0.2783310901749664 |
| original_fase2_0 | idade_bruta | 2 | 360.59999999999997 | 180.29999999999998 |
| original_fase2_0 | sensivel_direta | 35 | 216.4 | 6.182857142857143 |
| original_fase2_0 | geografia | 27 | 169.0 | 6.2592592592592595 |

## Graficos

- `graficos/fase4/lightgbm_fase2_2_performance/matriz_confusao.png`
- `graficos/fase4/lightgbm_fase2_2_performance/top_importancias.png`
- `graficos/fase4/lightgbm_fase2_2_performance/acuracia_por_fold.png`

## Observacao

Este experimento e performance-first. Ele pode usar variaveis sensiveis, geografia granular e proxies fortes. O resultado deve orientar otimizacao competitiva, nao decisao etica final.

A matriz completa da Fase 2.2 continua salva. A variante principal apenas seleciona quais colunas entram neste LightGBM especifico.
