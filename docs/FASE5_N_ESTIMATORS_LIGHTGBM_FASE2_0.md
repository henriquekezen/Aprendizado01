# Fase 5 - Variacoes de n_estimators LightGBM Fase 2.0

## Objetivo

Gerar exatamente 6 submissoes alternativas do modelo unico LightGBM Fase 2.0, variando apenas `n_estimators`, porque o usuario informou limite de 6 submits restantes no dia.

## Base

- Modelo campeao atual: LightGBM Fase 2.0 original
- Score conhecido do campeao: `60.64%`
- `n_estimators` do campeao: `171`
- Threshold: `0.5`
- Teste: `data/conjunto_de_teste (1).csv`
- Features: `1853`

## Submissoes Geradas

| n_estimators | arquivo | classe_0 | classe_1 | classe_0_pct | classe_1_pct | mudancas_vs_171 | prob_media_abs_diff_vs_171 | prob_min | prob_p25 | prob_media | prob_mediana | prob_p75 | prob_max | train_accuracy | train_precision | train_recall | train_f1 | train_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 130 | submissions/submissao_lightgbm_fase2_0_nest_130.csv | 2285 | 2715 | 45.7 | 54.3 | 166 | 0.012786 | 0.107934 | 0.411824 | 0.498253 | 0.513485 | 0.593924 | 0.809918 | 0.67405 | 0.660874 | 0.715 | 0.686873 | 0.740678 |
| 150 | submissions/submissao_lightgbm_fase2_0_nest_150.csv | 2337 | 2663 | 46.74 | 53.26 | 92 | 0.007544 | 0.099942 | 0.408292 | 0.497551 | 0.511687 | 0.595246 | 0.821805 | 0.6801 | 0.667785 | 0.7168 | 0.691425 | 0.748161 |
| 160 | submissions/submissao_lightgbm_fase2_0_nest_160.csv | 2337 | 2663 | 46.74 | 53.26 | 66 | 0.004862 | 0.097199 | 0.405647 | 0.497453 | 0.51162 | 0.596928 | 0.826526 | 0.68295 | 0.670933 | 0.7181 | 0.693716 | 0.752087 |
| 185 | submissions/submissao_lightgbm_fase2_0_nest_185.csv | 2339 | 2661 | 46.78 | 53.22 | 88 | 0.005918 | 0.095463 | 0.402648 | 0.497455 | 0.512214 | 0.60032 | 0.843754 | 0.68825 | 0.677343 | 0.719 | 0.69755 | 0.760708 |
| 210 | submissions/submissao_lightgbm_fase2_0_nest_210.csv | 2361 | 2639 | 47.22 | 52.78 | 146 | 0.010936 | 0.095198 | 0.398644 | 0.497637 | 0.510821 | 0.604937 | 0.85898 | 0.6939 | 0.683132 | 0.7233 | 0.702642 | 0.769254 |
| 250 | submissions/submissao_lightgbm_fase2_0_nest_250.csv | 2378 | 2622 | 47.56 | 52.44 | 215 | 0.017144 | 0.090421 | 0.395996 | 0.49756 | 0.50878 | 0.607982 | 0.862377 | 0.7051 | 0.694703 | 0.7318 | 0.712769 | 0.782047 |

## Ordem Recomendada de Submit

1. `submissions/submissao_lightgbm_fase2_0_nest_185.csv`
2. `submissions/submissao_lightgbm_fase2_0_nest_160.csv`
3. `submissions/submissao_lightgbm_fase2_0_nest_150.csv`
4. `submissions/submissao_lightgbm_fase2_0_nest_210.csv`
5. `submissions/submissao_lightgbm_fase2_0_nest_130.csv`
6. `submissions/submissao_lightgbm_fase2_0_nest_250.csv`

## Leitura

Os valores próximos de `171` são os mais importantes. Se `185` ou `160` superar `60.64%`, fazemos uma segunda rodada mais fina ao redor do melhor valor.
