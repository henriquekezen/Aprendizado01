# Fase 5 - Ensemble de Folds LightGBM Fase 2.0

## Objetivo

Gerar submissoes usando media de probabilidades de 5 modelos LightGBM treinados nos folds da Fase 2.0 original.

## Metodo

Cada modelo treina em 4/5 dos dados e valida em 1/5. O teste e previsto pelos 5 modelos, e a probabilidade final e a media das 5 probabilidades.

## Entrada

- Treino processado: `artifacts/fase2/X_treino_processado.npz`
- Teste bruto: `data/conjunto_de_teste (1).csv`
- Preprocessador: `artifacts/fase2/preprocessador.joblib`
- Features: `1853`

## Configuracao

- Modelo: `LGBMClassifier`
- `n_estimators=1000` com early stopping de 50 rounds por fold
- `learning_rate=0.05`
- `num_leaves=31`
- `random_state=42`
- Folds: `5`
- Melhores iteracoes: `[250, 185, 105, 180, 137]`
- Media das melhores iteracoes: `171.4`

## Performance OOF

| threshold | accuracy | precision | recall | f1 | roc_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.49 | 0.605 | 0.593383 | 0.6672 | 0.62813 | 0.64521 | 5428 | 4572 | 3328 | 6672 |
| 0.5 | 0.604 | 0.597342 | 0.6382 | 0.617095 | 0.64521 | 5698 | 4302 | 3618 | 6382 |

## Metricas Por Fold no Threshold 0.50

| threshold | accuracy | precision | recall | f1 | roc_auc | tn | fp | fn | tp | fold | train_size | valid_size | best_iteration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0.62375 | 0.612962 | 0.6715 | 0.640897 | 0.663656 | 1152 | 848 | 657 | 1343 | 1 | 16000 | 4000 | 250 |
| 0.5 | 0.61225 | 0.607571 | 0.634 | 0.620504 | 0.659948 | 1181 | 819 | 732 | 1268 | 2 | 16000 | 4000 | 185 |
| 0.5 | 0.587 | 0.580184 | 0.6295 | 0.603837 | 0.62588 | 1089 | 911 | 741 | 1259 | 3 | 16000 | 4000 | 105 |
| 0.5 | 0.6005 | 0.59882 | 0.609 | 0.603867 | 0.644266 | 1184 | 816 | 782 | 1218 | 4 | 16000 | 4000 | 180 |
| 0.5 | 0.5965 | 0.587648 | 0.647 | 0.615897 | 0.631728 | 1092 | 908 | 706 | 1294 | 5 | 16000 | 4000 | 137 |

## Submissoes Geradas

| threshold | arquivo | classe_0 | classe_1 | classe_0_pct | classe_1_pct | mudancas_vs_modelo_unico_050 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.49 | submissions/submissao_lightgbm_fase2_0_ensemble_folds_thr_049.csv | 2182 | 2818 | 43.64 | 56.36 | 309 |
| 0.5 | submissions/submissao_lightgbm_fase2_0_ensemble_folds_thr_050.csv | 2323 | 2677 | 46.46 | 53.54 | 282 |

## Probabilidades Medias no Teste

| estatistica | valor |
| --- | --- |
| min | 0.104162 |
| p25 | 0.408163 |
| media | 0.498269 |
| mediana | 0.51176 |
| p75 | 0.597251 |
| max | 0.834856 |

## Observacao

Esse ensemble nao usa todos os 20.000 dados em cada modelo, mas reduz variancia ao fazer media de 5 modelos. Como o melhor submit atual foi o modelo unico LightGBM 2.0 com threshold 0.50, os arquivos mais importantes para testar primeiro sao os thresholds `0.50` e `0.49`.
