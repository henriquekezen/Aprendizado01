# Fase 4 - LightGBM com Fase 2 Original

## Objetivo

Testar LightGBM usando a matriz original da Fase 2, antes da revisao etica 2.1. Este experimento e diagnostico/competitivo e nao substitui a trilha 2.1.

## Entradas

- `artifacts/fase2/X_treino_processado.npz`
- `artifacts/fase2/y_treino.csv`
- `artifacts/fase2/features_processadas.csv`

## Configuracao

- Modelo: `LGBMClassifier`
- `n_estimators=1000`
- `learning_rate=0.05`
- `num_leaves=31`
- Early stopping: 50 rounds
- Folds: `5`
- `random_state=42`
- Conjunto usado: `fase2_original_diagnostico`

## Resultado Geral

Acuracia media: `0.604`  
Desvio padrao da acuracia: `0.01428`  
Melhor iteracao media: `171.4`

### Metricas por Fold

| experimento | fold | train_size | test_size | best_iteration | accuracy | precision | recall | f1 | roc_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fase2_original_diagnostico | 1 | 16000 | 4000 | 250 | 0.62375 | 0.612962 | 0.6715 | 0.640897 | 0.663656 | 1152 | 848 | 657 | 1343 |
| fase2_original_diagnostico | 2 | 16000 | 4000 | 185 | 0.61225 | 0.607571 | 0.634 | 0.620504 | 0.659948 | 1181 | 819 | 732 | 1268 |
| fase2_original_diagnostico | 3 | 16000 | 4000 | 105 | 0.587 | 0.580184 | 0.6295 | 0.603837 | 0.62588 | 1089 | 911 | 741 | 1259 |
| fase2_original_diagnostico | 4 | 16000 | 4000 | 180 | 0.6005 | 0.59882 | 0.609 | 0.603867 | 0.644266 | 1184 | 816 | 782 | 1218 |
| fase2_original_diagnostico | 5 | 16000 | 4000 | 137 | 0.5965 | 0.587648 | 0.647 | 0.615897 | 0.631728 | 1092 | 908 | 706 | 1294 |

### Resumo das Metricas

| experimento | metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- |
| fase2_original_diagnostico | accuracy | 0.604 | 0.01428 | 0.587 | 0.62375 |
| fase2_original_diagnostico | precision | 0.597437 | 0.013593 | 0.580184 | 0.612962 |
| fase2_original_diagnostico | recall | 0.6382 | 0.023088 | 0.609 | 0.6715 |
| fase2_original_diagnostico | f1 | 0.617 | 0.01525 | 0.603837 | 0.640897 |
| fase2_original_diagnostico | roc_auc | 0.645096 | 0.016686 | 0.62588 | 0.663656 |

## Matriz de Confusao Agregada

| Real \ Predito | Bom pagador | Inadimplente |
| --- | --- | --- |
| Bom pagador | 5698 | 4302 |
| Inadimplente | 3618 | 6382 |

## Importancias

### Top 20 Features por Importancia

| feature | importancia_media_cv | variavel_original | grupo_diagnostico |
| --- | --- | --- | --- |
| numeric__renda_mensal_regular | 667.6 | renda_mensal_regular | demais_variaveis |
| numeric__idade | 572.6 | idade | proxy_ou_removida_na_fase2_1 |
| numeric__meses_na_residencia | 350.8 | meses_na_residencia | demais_variaveis |
| numeric__qtde_dependentes | 157.8 | qtde_dependentes | demais_variaveis |
| numeric__renda_mensal_regular_log1p | 100.6 | renda_mensal_regular | demais_variaveis |
| categorical__estado_civil_2 | 83.2 | estado_civil | demais_variaveis |
| categorical__sexo_F | 68.2 | sexo | sensivel_direta |
| numeric__meses_na_residencia_log1p | 67.0 | meses_na_residencia | demais_variaveis |
| categorical__dia_vencimento_25 | 66.8 | dia_vencimento | demais_variaveis |
| categorical__dia_vencimento_10 | 63.8 | dia_vencimento | demais_variaveis |
| categorical__possui_telefone_residencial_N | 58.2 | possui_telefone_residencial | demais_variaveis |
| categorical__estado_civil_1 | 49.4 | estado_civil | demais_variaveis |
| categorical__tipo_residencia_2.0 | 48.6 | tipo_residencia | demais_variaveis |
| categorical__vinculo_formal_com_empresa_N | 46.8 | vinculo_formal_com_empresa | demais_variaveis |
| numeric__renda_extra | 46.2 | renda_extra | demais_variaveis |
| categorical__possui_cartao_mastercard_0 | 45.4 | possui_cartao_mastercard | demais_variaveis |
| categorical__codigo_area_telefone_residencial_  | 43.6 | codigo_area_telefone_residencial | proxy_ou_removida_na_fase2_1 |
| categorical__profissao_9.0 | 42.2 | profissao | demais_variaveis |
| numeric__valor_patrimonio_pessoal | 41.2 | valor_patrimonio_pessoal | demais_variaveis |
| categorical__codigo_area_telefone_residencial_81 | 39.6 | codigo_area_telefone_residencial | proxy_ou_removida_na_fase2_1 |

### Top 15 Variaveis Originais

| variavel_original | grupo_diagnostico | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- |
| renda_mensal_regular | demais_variaveis | 3 | 768.4 | 256.1333333333333 |
| idade | proxy_ou_removida_na_fase2_1 | 2 | 575.0 | 287.5 |
| local_onde_reside | proxy_ou_removida_na_fase2_1 | 743 | 483.0 | 0.6500672947510094 |
| codigo_area_telefone_residencial | proxy_ou_removida_na_fase2_1 | 81 | 420.4 | 5.190123456790123 |
| meses_na_residencia | demais_variaveis | 3 | 417.8 | 139.26666666666668 |
| dia_vencimento | demais_variaveis | 6 | 241.0 | 40.166666666666664 |
| estado_onde_reside | proxy_ou_removida_na_fase2_1 | 27 | 217.2 | 8.044444444444444 |
| estado_onde_nasceu | sensivel_direta | 28 | 196.0 | 7.0 |
| qtde_dependentes | demais_variaveis | 3 | 178.8 | 59.6 |
| estado_civil | demais_variaveis | 8 | 172.0 | 21.5 |
| profissao | demais_variaveis | 19 | 137.6 | 7.242105263157894 |
| ocupacao | demais_variaveis | 7 | 124.2 | 17.742857142857144 |
| tipo_residencia | demais_variaveis | 7 | 116.2 | 16.6 |
| estado_onde_trabalha | proxy_ou_removida_na_fase2_1 | 28 | 109.2 | 3.9 |
| sexo | sensivel_direta | 4 | 107.4 | 26.85 |

### Importancia por Grupo Diagnostico

| grupo_diagnostico | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- |
| demais_variaveis | 117 | 2846.8 | 24.331623931623934 |
| proxy_ou_removida_na_fase2_1 | 1701 | 1983.2 | 1.1659024103468547 |
| sensivel_direta | 35 | 312.0 | 8.914285714285715 |

## Graficos

- `graficos/fase4/lightgbm_fase2_original/matriz_confusao.png`
- `graficos/fase4/lightgbm_fase2_original/top_importancias.png`
- `graficos/fase4/lightgbm_fase2_original/acuracia_por_fold.png`

## Observacao

Este experimento pode conter variaveis sensiveis/proxies fortes removidos na Fase 2.1. Portanto, deve ser lido como medida de teto bruto e potencial competitivo, nao como modelo final etico.
