# Fase 5 - Submissao LightGBM Fase 2.0 Original

## Objetivo

Gerar uma submissao usando a trilha bruta/original da Fase 2.0, para comparar contra as submissoes da Fase 2.1 e Fase 2.2.

## Entrada

- Treino: `data/conjunto_de_treinamento.csv`
- Teste: `data/conjunto_de_teste (1).csv`
- Preprocessador: `artifacts/fase2/preprocessador.joblib`
- Features: `artifacts/fase2/features_processadas.csv`

## Modelo Final

- Modelo: `LGBMClassifier`
- Base: Fase 2.0 original
- Features usadas: `1853`
- Linhas de treino: `20000`
- Linhas de teste: `5000`
- `n_estimators`: `171`
- Threshold de classificacao: `0.5`

## Referencia de Validacao Cruzada

| experimento | metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- |
| fase2_original_diagnostico | accuracy | 0.604 | 0.01428 | 0.587 | 0.62375 |
| fase2_original_diagnostico | precision | 0.597437 | 0.013593 | 0.580184 | 0.612962 |
| fase2_original_diagnostico | recall | 0.6382 | 0.023088 | 0.609 | 0.6715 |
| fase2_original_diagnostico | f1 | 0.617 | 0.01525 | 0.603837 | 0.640897 |
| fase2_original_diagnostico | roc_auc | 0.645096 | 0.016686 | 0.62588 | 0.663656 |

## Saidas

- Submissao: `submissions/submissao_lightgbm_fase2_0_original.csv`
- Modelo final: `artifacts/fase5/lightgbm_fase2_0_original/modelo_final_lightgbm_fase2_0.joblib`
- Probabilidades: `artifacts/fase5/lightgbm_fase2_0_original/probabilidades_teste.csv`
- Metadata: `artifacts/fase5/lightgbm_fase2_0_original/metadata.json`

## Distribuicao das Predicoes no Teste

| inadimplente | quantidade | percentual |
| --- | --- | --- |
| 0 | 2339 | 46.78 |
| 1 | 2661 | 53.22 |

## Resumo das Probabilidades no Teste

| estatistica | valor |
| --- | --- |
| min | 0.096698 |
| p25 | 0.404407 |
| media | 0.497203 |
| mediana | 0.511996 |
| p75 | 0.597707 |
| max | 0.835071 |

## Metricas In-sample no Treino

| metrica | valor |
| --- | --- |
| accuracy | 0.6862 |
| precision | 0.674737 |
| recall | 0.719 |
| f1 | 0.696166 |
| roc_auc | 0.755845 |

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
