# Fase 4 - XGBoost com Fase 2.2 Performance First

## Objetivo

Testar XGBoost usando a variante selecionada da Fase 2.2. O objetivo e comparar um segundo modelo robusto de boosting contra o LightGBM ja executado.

## Entradas

- `artifacts/fase2_2_performance/X_treino_performance_selecionado.npz`
- `artifacts/fase2_2_performance/y_treino.csv`
- `artifacts/fase2_2_performance/features_performance_selecionadas.csv`
- `artifacts/fase2_2_performance/feature_metadata_selecionado.csv`
- `artifacts/fase2_2_performance/selected_variant.json`

## Configuracao

- Modelo: `XGBClassifier`
- `n_estimators=1000`
- `learning_rate=0.05`
- `max_depth=3`
- `min_child_weight=1`
- `subsample=0.9`
- `colsample_bytree=0.9`
- Regularizacao: `reg_alpha=0.0`, `reg_lambda=1.0`
- Early stopping: 50 rounds
- Folds: `5`
- `random_state=42`
- Variante usada: `original_plus_engineered_core`

## Resultado Geral

Acuracia media: `0.6027`  
Desvio padrao da acuracia: `0.01508`  
Melhor iteracao media: `524.2`

### Comparacoes

| metrica | xgboost_media | xgboost_desvio | lightgbm_fase2_2_media | lightgbm_fase2_2_desvio | delta_vs_lightgbm_fase2_2_pp | lightgbm_fase2_0_media | lightgbm_fase2_0_desvio | delta_vs_lightgbm_fase2_0_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| accuracy | 0.6027 | 0.01508 | 0.60475 | 0.011197 | -0.205 | 0.604 | 0.01428 | -0.13 |
| precision | 0.594997 | 0.014601 | 0.598073 | 0.011037 | -0.308 | 0.597437 | 0.013593 | -0.244 |
| recall | 0.644 | 0.019039 | 0.6393 | 0.017736 | 0.47 | 0.6382 | 0.023088 | 0.58 |
| f1 | 0.618429 | 0.014188 | 0.617899 | 0.011499 | 0.053 | 0.617 | 0.01525 | 0.143 |
| roc_auc | 0.646591 | 0.016508 | 0.643818 | 0.01348 | 0.277 | 0.645096 | 0.016686 | 0.15 |

### Busca Rapida de Hiperparametros

| config | accuracy | accuracy_std | roc_auc | f1 | recall | precision | best_iter_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| depth3_mcw1_lr005 | 0.6027 | 0.01508 | 0.646591 | 0.618429 | 0.644 | 0.594997 | 524.2 |
| depth4_mcw5_lr005 | 0.60165 | 0.015405 | 0.64696 | 0.613863 | 0.6334 | 0.595649 | 488.8 |
| depth3_mcw5_lr005 | 0.6012 | 0.014525 | 0.647505 | 0.615771 | 0.6391 | 0.594168 | 617.0 |
| depth5_mcw10_lr003 | 0.59925 | 0.013305 | 0.64328 | 0.611054 | 0.6296 | 0.593756 | 470.4 |

### Metricas por Fold

| experimento | fold | train_size | test_size | best_iteration | accuracy | precision | recall | f1 | roc_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_fase2_2_performance_selected | 1 | 16000 | 4000 | 663 | 0.621 | 0.608715 | 0.6775 | 0.641268 | 0.66445 | 1129 | 871 | 645 | 1355 |
| xgboost_fase2_2_performance_selected | 2 | 16000 | 4000 | 527 | 0.60925 | 0.604196 | 0.6335 | 0.618501 | 0.660915 | 1170 | 830 | 733 | 1267 |
| xgboost_fase2_2_performance_selected | 3 | 16000 | 4000 | 512 | 0.58525 | 0.577818 | 0.633 | 0.604152 | 0.629282 | 1075 | 925 | 734 | 1266 |
| xgboost_fase2_2_performance_selected | 4 | 16000 | 4000 | 507 | 0.609 | 0.603711 | 0.6345 | 0.618723 | 0.647975 | 1167 | 833 | 731 | 1269 |
| xgboost_fase2_2_performance_selected | 5 | 16000 | 4000 | 412 | 0.589 | 0.580543 | 0.6415 | 0.609501 | 0.630332 | 1073 | 927 | 717 | 1283 |

### Resumo das Metricas

| experimento | metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- |
| xgboost_fase2_2_performance_selected | accuracy | 0.6027 | 0.01508 | 0.58525 | 0.621 |
| xgboost_fase2_2_performance_selected | precision | 0.594997 | 0.014601 | 0.577818 | 0.608715 |
| xgboost_fase2_2_performance_selected | recall | 0.644 | 0.019039 | 0.633 | 0.6775 |
| xgboost_fase2_2_performance_selected | f1 | 0.618429 | 0.014188 | 0.604152 | 0.641268 |
| xgboost_fase2_2_performance_selected | roc_auc | 0.646591 | 0.016508 | 0.629282 | 0.66445 |

## Matriz de Confusao Agregada

| Real \ Predito | Bom pagador | Inadimplente |
| --- | --- | --- |
| Bom pagador | 5614 | 4386 |
| Inadimplente | 3560 | 6440 |

## Importancias

### Top 20 Features por Importancia

| feature | importancia_media_cv | variavel_base | origem | grupo_risco_performance |
| --- | --- | --- | --- | --- |
| numeric__sem_telefone | 0.013919926434755325 | sem_telefone | engenheirada_fase2_2 | demais_variaveis |
| categorical__codigo_area_telefone_residencial_  | 0.012707787938416005 | codigo_area_telefone_residencial | original_fase2_0 | geografia_proxy |
| categorical__ocupacao_1.0 | 0.010370687115937471 | ocupacao | original_fase2_0 | demais_variaveis |
| numeric__tel_residencial_bin | 0.008875494357198477 | tel_residencial_bin | engenheirada_fase2_2 | demais_variaveis |
| categorical__codigo_area_telefone_residencial_58 | 0.006886190176010132 | codigo_area_telefone_residencial | original_fase2_0 | geografia_proxy |
| numeric__idade | 0.006091816816478968 | idade | original_fase2_0 | idade_bruta |
| categorical__dia_vencimento_25 | 0.005917587876319885 | dia_vencimento | original_fase2_0 | demais_variaveis |
| categorical__codigo_area_telefone_residencial_81 | 0.005077187716960907 | codigo_area_telefone_residencial | original_fase2_0 | geografia_proxy |
| categorical__codigo_area_telefone_residencial_120 | 0.004711479041725397 | codigo_area_telefone_residencial | original_fase2_0 | geografia_proxy |
| categorical__local_onde_trabalha_790.0 | 0.004537498438730836 | local_onde_trabalha | original_fase2_0 | geografia_granular |
| categorical__estado_civil_1 | 0.0043700989335775375 | estado_civil | original_fase2_0 | demais_variaveis |
| categorical__possui_telefone_residencial_N | 0.004137564916163683 | possui_telefone_residencial | original_fase2_0 | demais_variaveis |
| categorical__tipo_residencia_2.0 | 0.0041307589504867796 | tipo_residencia | original_fase2_0 | demais_variaveis |
| categorical__estado_onde_reside_CE | 0.004095626482740045 | estado_onde_reside | original_fase2_0 | geografia |
| categorical__estado_onde_reside_AL | 0.0040733824018388985 | estado_onde_reside | original_fase2_0 | geografia |
| categorical__sexo_M | 0.003930724086239934 | sexo | original_fase2_0 | sensivel_direta |
| categorical__produto_solicitado_7 | 0.0038487397599965335 | produto_solicitado | original_fase2_0 | demais_variaveis |
| categorical__dia_vencimento_10 | 0.003846391616389155 | dia_vencimento | original_fase2_0 | demais_variaveis |
| categorical__estado_onde_reside_SC | 0.0037998266983777285 | estado_onde_reside | original_fase2_0 | geografia |
| categorical__estado_onde_trabalha_MG | 0.0037944512907415627 | estado_onde_trabalha | original_fase2_0 | geografia_proxy |

### Top 15 Variaveis Base

| variavel_base | origem | grupo_risco_performance | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- | --- |
| local_onde_reside | original_fase2_0 | geografia_granular | 743 | 0.3408840978110675 | 0.00045879420970533984 |
| local_onde_trabalha | original_fase2_0 | geografia_granular | 743 | 0.12986603376921266 | 0.0001747860481416052 |
| codigo_area_telefone_residencial | original_fase2_0 | geografia_proxy | 81 | 0.10926707853795961 | 0.001348976278246415 |
| estado_onde_reside | original_fase2_0 | geografia | 27 | 0.045624656486324966 | 0.0016898020920861098 |
| codigo_area_telefone_trabalho | original_fase2_0 | geografia_proxy | 77 | 0.04545032290043309 | 0.0005902639337718583 |
| estado_onde_nasceu | original_fase2_0 | sensivel_direta | 28 | 0.037989431142341344 | 0.0013567653979407624 |
| estado_onde_trabalha | original_fase2_0 | geografia_proxy | 28 | 0.02527805349091068 | 0.0009027876246753814 |
| profissao | original_fase2_0 | demais_variaveis | 19 | 0.02405979831237346 | 0.0012663051743354453 |
| ocupacao | original_fase2_0 | demais_variaveis | 7 | 0.020281692128628494 | 0.0028973845898040704 |
| dia_vencimento | original_fase2_0 | demais_variaveis | 6 | 0.019333954504691064 | 0.003222325750781844 |
| profissao_companheiro | original_fase2_0 | demais_variaveis | 15 | 0.01589584876783192 | 0.0010597232511887946 |
| estado_civil | original_fase2_0 | demais_variaveis | 8 | 0.015714083425700666 | 0.0019642604282125832 |
| sem_telefone | engenheirada_fase2_2 | demais_variaveis | 1 | 0.013919926434755325 | 0.013919926434755325 |
| tipo_residencia | original_fase2_0 | demais_variaveis | 7 | 0.013306106645086403 | 0.001900872377869486 |
| grau_instrucao_companheiro | original_fase2_0 | demais_variaveis | 7 | 0.013013553724158555 | 0.0018590791034512222 |

### Importancia por Grupo

| origem | grupo_risco_performance | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- |
| original_fase2_0 | geografia_granular | 1486 | 0.4707501315802801 | 0.0003167901289234725 |
| original_fase2_0 | demais_variaveis | 117 | 0.19058855346584097 | 0.0016289619954345381 |
| original_fase2_0 | geografia_proxy | 186 | 0.17999545492930338 | 0.0009677174996199106 |
| engenheirada_fase2_2 | demais_variaveis | 31 | 0.05730382911860943 | 0.0018485106167293365 |
| original_fase2_0 | sensivel_direta | 35 | 0.048828004428651185 | 0.0013950858408186054 |
| original_fase2_0 | geografia | 27 | 0.045624656486324966 | 0.0016898020920861098 |
| original_fase2_0 | idade_bruta | 2 | 0.006909386347979307 | 0.0034546931739896534 |

## Graficos

- `graficos/fase4/xgboost_fase2_2_performance/matriz_confusao.png`
- `graficos/fase4/xgboost_fase2_2_performance/top_importancias.png`
- `graficos/fase4/xgboost_fase2_2_performance/acuracia_por_fold.png`

## Observacao

Este experimento continua sendo performance-first. A matriz selecionada ainda pode conter variaveis sensiveis, geografia granular e proxies fortes; portanto, o resultado e competitivo/diagnostico, nao uma decisao etica final.
