# Fase 5 - Thresholds LightGBM Fase 2.0

## Objetivo

Gerar varias submissoes alterando apenas o threshold do melhor modelo atual: LightGBM com Fase 2.0 original.

## Modelo Base

- Modelo: `LightGBM`
- Base: `fase2_0_original`
- Submissao original: `submissions/submissao_lightgbm_fase2_0_original.csv`
- Threshold original: `0.50`
- Placar informado pelo usuario: `60.64%`
- Features: `1853`
- Arvores: `171`

## Arquivos Gerados

| threshold | arquivo | classe_0 | classe_1 | classe_0_pct | classe_1_pct | mudancas_vs_050 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.47 | submissions/submissao_lightgbm_fase2_0_thr_047.csv | 1969 | 3031 | 39.38 | 60.62 | 370 |
| 0.48 | submissions/submissao_lightgbm_fase2_0_thr_048.csv | 2079 | 2921 | 41.58 | 58.42 | 260 |
| 0.49 | submissions/submissao_lightgbm_fase2_0_thr_049.csv | 2209 | 2791 | 44.18 | 55.82 | 130 |
| 0.5 | submissions/submissao_lightgbm_fase2_0_thr_050.csv | 2339 | 2661 | 46.78 | 53.22 | 0 |
| 0.51 | submissions/submissao_lightgbm_fase2_0_thr_051.csv | 2470 | 2530 | 49.4 | 50.6 | 131 |
| 0.52 | submissions/submissao_lightgbm_fase2_0_thr_052.csv | 2620 | 2380 | 52.4 | 47.6 | 281 |
| 0.53 | submissions/submissao_lightgbm_fase2_0_thr_053.csv | 2763 | 2237 | 55.26 | 44.74 | 424 |
| 0.54 | submissions/submissao_lightgbm_fase2_0_thr_054.csv | 2911 | 2089 | 58.22 | 41.78 | 572 |
| 0.55 | submissions/submissao_lightgbm_fase2_0_thr_055.csv | 3048 | 1952 | 60.96 | 39.04 | 709 |

## Como Usar

Suba os CSVs no sistema e anote o placar de cada threshold. Se houver limite de submits, priorize:

1. `submissions/submissao_lightgbm_fase2_0_thr_051.csv`
2. `submissions/submissao_lightgbm_fase2_0_thr_052.csv`
3. `submissions/submissao_lightgbm_fase2_0_thr_049.csv`

## Leitura

Threshold maior reduz a quantidade de previsoes `1`. Threshold menor aumenta a quantidade de previsoes `1`.

Como o arquivo original marcou 53.22% como `1`, os thresholds acima de `0.50` testam se o modelo estava acusando inadimplencia demais.
