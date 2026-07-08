# Fase 4 - Performance

## Base Usada

- Pre-processamento: Fase 2.2 performance-first
- Variante selecionada: `original_plus_engineered_core`
- Matriz: `artifacts/fase2_2_performance/X_treino_performance_selecionado.npz`
- Tamanho: 20.000 linhas x 1.884 features
- Validacao: 5 folds estratificados
- Observacao: esta trilha e competitiva/diagnostica, nao etica final.

## Modelos Testados

| Modelo | Accuracy | Desvio Accuracy | Precision | Recall | F1 | ROC AUC | Leitura principal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LightGBM | 0.604750 | 0.011197 | 0.598073 | 0.639300 | 0.617899 | 0.643818 | Melhor acuracia; principal candidato se a metrica final for accuracy. |
| XGBoost | 0.602700 | 0.015080 | 0.594997 | 0.644000 | 0.618429 | 0.646591 | Melhor recall, F1 e ROC AUC; candidato relevante se ajustarmos threshold ou se a metrica final nao for accuracy pura. |

## Comparacao Direta

| Metrica | Melhor modelo | Diferenca |
| --- | --- | ---: |
| Accuracy | LightGBM | +0.205 p.p. sobre XGBoost |
| Precision | LightGBM | +0.308 p.p. sobre XGBoost |
| Recall | XGBoost | +0.470 p.p. sobre LightGBM |
| F1 | XGBoost | +0.053 p.p. sobre LightGBM |
| ROC AUC | XGBoost | +0.277 p.p. sobre LightGBM |

## Decisao Atual

Para submissao ou avaliacao por acuracia, manter LightGBM como modelo principal da trilha performance.

Manter XGBoost como candidato secundario, porque ele ranqueia melhor os casos por probabilidade e recupera mais inadimplentes. Isso pode ser util se a proxima etapa envolver ajuste de threshold, ensemble ou metrica baseada em probabilidade.

## Artefatos

- LightGBM: `artifacts/fase4/lightgbm_fase2_2_performance/`
- XGBoost: `artifacts/fase4/xgboost_fase2_2_performance/`
- Relatorio LightGBM: `docs/FASE4_LIGHTGBM_FASE2_2_PERFORMANCE.md`
- Relatorio XGBoost: `docs/FASE4_XGBOOST_FASE2_2_PERFORMANCE.md`
