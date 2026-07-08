# Fase 5 - Submissao XGBoost Fase 2.0 Original

## Objetivo

Gerar uma submissao usando XGBoost sobre a base bruta/original da Fase 2.0, para comparar contra o LightGBM 2.0.

## Entrada

- Treino processado: `artifacts/fase2/X_treino_processado.npz`
- Teste bruto: `data/conjunto_de_teste (1).csv`
- Preprocessador: `artifacts/fase2/preprocessador.joblib`
- Features: `artifacts/fase2/features_processadas.csv`

## Modelo Final

- Modelo: `XGBClassifier`
- Base: Fase 2.0 original
- Features usadas: `1853`
- Linhas de treino: `20000`
- Linhas de teste: `5000`
- `n_estimators`: `717`
- `learning_rate`: `0.05`
- `max_depth`: `3`
- Threshold de classificacao: `0.5`

`n_estimators` foi definido pela media das melhores iteracoes na validacao cruzada deste proprio XGBoost 2.0.

## Validacao Cruzada XGBoost 2.0

| metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- |
| accuracy | 0.60345 | 0.018476 | 0.58425 | 0.623 |
| precision | 0.595188 | 0.018247 | 0.576141 | 0.614143 |
| recall | 0.6482 | 0.017323 | 0.635 | 0.678 |
| f1 | 0.62047 | 0.01572 | 0.605269 | 0.642654 |
| roc_auc | 0.647123 | 0.017484 | 0.628078 | 0.667258 |

### Por Fold

| fold | best_iteration | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 914 | 0.623 | 0.610811 | 0.678 | 0.642654 | 0.667258 |
| 2 | 872 | 0.62025 | 0.614143 | 0.647 | 0.630144 | 0.662764 |
| 3 | 512 | 0.58425 | 0.576141 | 0.6375 | 0.605269 | 0.628078 |
| 4 | 622 | 0.6045 | 0.598492 | 0.635 | 0.616206 | 0.644676 |
| 5 | 663 | 0.58525 | 0.576355 | 0.6435 | 0.608079 | 0.632838 |

## Comparacao Interna Contra LightGBM 2.0

| metrica | xgboost_media | xgboost_desvio | lightgbm_2_0_media | lightgbm_2_0_desvio | delta_vs_lightgbm_2_0_pp |
| --- | --- | --- | --- | --- | --- |
| accuracy | 0.60345 | 0.018476 | 0.604 | 0.01428 | -0.055 |
| precision | 0.595188 | 0.018247 | 0.597437 | 0.013593 | -0.225 |
| recall | 0.6482 | 0.017323 | 0.6382 | 0.023088 | 1.0 |
| f1 | 0.62047 | 0.01572 | 0.617 | 0.01525 | 0.347 |
| roc_auc | 0.647123 | 0.017484 | 0.645096 | 0.016686 | 0.203 |

## Saidas

- Submissao: `submissions/submissao_xgboost_fase2_0_original.csv`
- Modelo final: `artifacts/fase5/xgboost_fase2_0_original/modelo_final_xgboost_fase2_0.joblib`
- Probabilidades: `artifacts/fase5/xgboost_fase2_0_original/probabilidades_teste.csv`
- Metadata: `artifacts/fase5/xgboost_fase2_0_original/metadata.json`

## Distribuicao das Predicoes no Teste

| inadimplente | quantidade | percentual |
| --- | --- | --- |
| 0 | 2304 | 46.08 |
| 1 | 2696 | 53.92 |

## Resumo das Probabilidades no Teste

| estatistica | valor |
| --- | --- |
| min | 0.116186 |
| p25 | 0.417776 |
| media | 0.498905 |
| mediana | 0.514055 |
| p75 | 0.587033 |
| max | 0.910591 |

## Metricas In-sample no Treino

| metrica | valor |
| --- | --- |
| accuracy | 0.66435 |
| precision | 0.650988 |
| recall | 0.7086 |
| f1 | 0.678573 |
| roc_auc | 0.73035 |

As metricas in-sample nao estimam performance real. A referencia honesta continua sendo a validacao cruzada.

## Amostra da Submissao

| id_solicitante | inadimplente |
| --- | --- |
| 20001 | 1 |
| 20002 | 1 |
| 20003 | 1 |
| 20004 | 0 |
| 20005 | 0 |
| 20006 | 0 |
| 20007 | 0 |
| 20008 | 1 |
| 20009 | 1 |
| 20010 | 1 |

## Observacao

Esta submissao usa a trilha bruta da Fase 2.0. Ela pode conter variaveis sensiveis, geografia granular e proxies fortes.
