# Fase 5 - Submissao LightGBM

## Objetivo

Treinar o modelo principal da trilha performance em todos os 20.000 registros rotulados e gerar o arquivo de resposta para os 5.000 registros de teste.

## Entrada

- Treino: `data/conjunto_de_treinamento.csv`
- Teste: `data/conjunto_de_teste (1).csv`
- Preprocessador: `artifacts/fase2_2_performance/preprocessador_performance.joblib`
- Variante selecionada: `original_plus_engineered_core`
- Features selecionadas: `artifacts/fase2_2_performance/features_performance_selecionadas.csv`

## Modelo Final

- Modelo: `LGBMClassifier`
- Base: Fase 2.2 performance-first
- Features usadas: `1884`
- Linhas de treino: `20000`
- Linhas de teste: `5000`
- `n_estimators`: `149`
- `learning_rate`: `0.05`
- `num_leaves`: `31`
- Threshold de classificacao: `0.5`

O valor de `n_estimators` foi definido pela media das melhores iteracoes observadas na validacao cruzada da Fase 4.

## Saidas

- Submissao: `submissions/submissao_lightgbm_fase2_2_performance.csv`
- Modelo final: `artifacts/fase5/lightgbm_fase2_2_performance/modelo_final_lightgbm.joblib`
- Probabilidades: `artifacts/fase5/lightgbm_fase2_2_performance/probabilidades_teste.csv`
- Predicoes: `artifacts/fase5/lightgbm_fase2_2_performance/predicoes_teste.csv`
- Metadata: `artifacts/fase5/lightgbm_fase2_2_performance/metadata.json`

## Distribuicao das Predicoes no Teste

| inadimplente | quantidade | percentual |
| --- | --- | --- |
| 0 | 2354 | 47.08 |
| 1 | 2646 | 52.92 |

## Resumo das Probabilidades no Teste

| estatistica | valor |
| --- | --- |
| min | 0.084222 |
| p25 | 0.408888 |
| media | 0.49797 |
| mediana | 0.509846 |
| p75 | 0.597297 |
| max | 0.81634 |

## Metricas In-sample no Treino

| metrica | valor |
| --- | --- |
| accuracy | 0.6879 |
| precision | 0.677969 |
| recall | 0.7158 |
| f1 | 0.696371 |
| roc_auc | 0.760013 |

Estas metricas in-sample nao estimam performance real, porque o modelo foi avaliado nos mesmos dados em que treinou. A referencia honesta de performance continua sendo a validacao cruzada da Fase 4.

## Amostra da Submissao

| id_solicitante | inadimplente |
| --- | --- |
| 20001 | 1 |
| 20002 | 0 |
| 20003 | 1 |
| 20004 | 0 |
| 20005 | 0 |
| 20006 | 0 |
| 20007 | 0 |
| 20008 | 1 |
| 20009 | 0 |
| 20010 | 1 |

## Observacao

Esta submissao usa a trilha performance-first. Ela pode conter variaveis sensiveis, geografia granular e proxies fortes, portanto nao representa o modelo etico final.
