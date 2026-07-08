# Fase 5 - Submissao LightGBM Fase 2.1

## Objetivo

Gerar uma submissao usando a melhor trilha etica/balanceada da Fase 2.1, para comparar contra a submissao performance-first da Fase 2.2.

## Entrada

- Treino: `data/conjunto_de_treinamento.csv`
- Teste: `data/conjunto_de_teste (1).csv`
- Preprocessador: `artifacts/fase2_revisao/preprocessador_balanceado.joblib`
- Features: `artifacts/fase2_revisao/features_balanceadas.csv`

## Modelo Final

- Modelo: `LGBMClassifier`
- Base: Fase 2.1 revisao/balanceada
- Features usadas: `134`
- Linhas de treino: `20000`
- Linhas de teste: `5000`
- `n_estimators`: `101`
- Threshold de classificacao: `0.5`

## Referencia de Validacao Cruzada

| experimento | metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- |
| balanceado | accuracy | 0.5882 | 0.010644 | 0.57325 | 0.5985 |
| balanceado | precision | 0.580873 | 0.011187 | 0.56614 | 0.592142 |
| balanceado | recall | 0.6346 | 0.005628 | 0.627 | 0.6425 |
| balanceado | f1 | 0.6065 | 0.006891 | 0.595018 | 0.61189 |
| balanceado | roc_auc | 0.627939 | 0.017287 | 0.606571 | 0.649219 |

## Saidas

- Submissao: `submissions/submissao_lightgbm_fase2_1_balanceado.csv`
- Modelo final: `artifacts/fase5/lightgbm_fase2_1_balanceado/modelo_final_lightgbm_fase2_1.joblib`
- Probabilidades: `artifacts/fase5/lightgbm_fase2_1_balanceado/probabilidades_teste.csv`
- Metadata: `artifacts/fase5/lightgbm_fase2_1_balanceado/metadata.json`

## Distribuicao das Predicoes no Teste

| inadimplente | quantidade | percentual |
| --- | --- | --- |
| 0 | 2301 | 46.02 |
| 1 | 2699 | 53.98 |

## Resumo das Probabilidades no Teste

| estatistica | valor |
| --- | --- |
| min | 0.151501 |
| p25 | 0.431949 |
| media | 0.498037 |
| mediana | 0.511486 |
| p75 | 0.577377 |
| max | 0.822031 |

## Metricas In-sample no Treino

| metrica | valor |
| --- | --- |
| accuracy | 0.6495 |
| precision | 0.63698 |
| recall | 0.6952 |
| f1 | 0.664818 |
| roc_auc | 0.713409 |

As metricas in-sample nao estimam performance real. A referencia honesta continua sendo a validacao cruzada.

## Amostra da Submissao

| id_solicitante | inadimplente |
| --- | --- |
| 20001 | 0 |
| 20002 | 0 |
| 20003 | 0 |
| 20004 | 0 |
| 20005 | 0 |
| 20006 | 1 |
| 20007 | 0 |
| 20008 | 1 |
| 20009 | 1 |
| 20010 | 1 |
