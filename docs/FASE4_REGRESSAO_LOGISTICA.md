# Fase 4 - Regressao Logistica

## Objetivo

Treinar o primeiro modelo da Fase 4 usando regressao logistica como baseline interpretavel. O treinamento segue validacao cruzada estratificada em 5 blocos: em cada rodada, 4 blocos treinam o modelo e 1 bloco fica como prova. Cada registro e testado exatamente uma vez nas predicoes out-of-fold.

## Entradas

- `artifacts/fase2_revisao/X_treino_balanceado.npz`
- `artifacts/fase2_revisao/y_treino.csv`
- `artifacts/fase3/features_balanceadas.csv`
- `artifacts/fase2_revisao/feature_metadata.csv`
- `artifacts/fase3/variaveis_auditoria_referencia.csv`

## Configuracao

- Modelo: `LogisticRegression`
- Solver: `liblinear`
- Penalizacao: `l2`
- `C=1.0`
- `max_iter=1000`
- Folds: `5`
- `random_state=42`
- Conjunto usado: `balanceado`

Variaveis sensiveis diretas nao entram no modelo. Elas foram usadas apenas para auditoria posterior das predicoes.

## Resultado Geral

Acuracia media: `0.5857`  
Desvio padrao da acuracia: `0.011695`

### Metricas por Fold

| experimento | fold | train_size | test_size | accuracy | precision | recall | f1 | roc_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanceado | 1 | 16000 | 4000 | 0.58975 | 0.583295 | 0.6285 | 0.605054 | 0.62591 | 1102 | 898 | 743 | 1257 |
| balanceado | 2 | 16000 | 4000 | 0.6005 | 0.598049 | 0.613 | 0.605432 | 0.645755 | 1176 | 824 | 774 | 1226 |
| balanceado | 3 | 16000 | 4000 | 0.57425 | 0.569817 | 0.606 | 0.587352 | 0.600393 | 1085 | 915 | 788 | 1212 |
| balanceado | 4 | 16000 | 4000 | 0.59075 | 0.589453 | 0.598 | 0.593696 | 0.623524 | 1167 | 833 | 804 | 1196 |
| balanceado | 5 | 16000 | 4000 | 0.57325 | 0.570399 | 0.5935 | 0.58172 | 0.599071 | 1106 | 894 | 813 | 1187 |

### Resumo das Metricas

| experimento | metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- |
| balanceado | accuracy | 0.5857 | 0.011695 | 0.57325 | 0.6005 |
| balanceado | precision | 0.582203 | 0.012223 | 0.569817 | 0.598049 |
| balanceado | recall | 0.6078 | 0.013778 | 0.5935 | 0.6285 |
| balanceado | f1 | 0.594651 | 0.010558 | 0.58172 | 0.605432 |
| balanceado | roc_auc | 0.618931 | 0.019541 | 0.599071 | 0.645755 |

## Matriz de Confusao Agregada

| Real \ Predito | Bom pagador | Inadimplente |
| --- | --- | --- |
| Bom pagador | 5636 | 4364 |
| Inadimplente | 3922 | 6078 |

## Coeficientes

Os coeficientes sao medias dos coeficientes aprendidos nos 5 folds. Eles indicam associacao no modelo linear, nao causalidade.

### Top 20 Coeficientes por Valor Absoluto

| feature | coeficiente_medio_cv | abs_coeficiente_medio_cv | variavel_original | grupo_etico | asterisco_performance |
| --- | --- | --- | --- | --- | --- |
| categorical__faixa_etaria_18-24 | 0.48926692019230184 | 0.48926692019230184 | faixa_etaria | idade_controlada | True |
| categorical__faixa_etaria_55-64 | -0.48404698535800517 | 0.48404698535800517 | faixa_etaria | idade_controlada | True |
| categorical__faixa_etaria_65+ | -0.39504516875592227 | 0.39504516875592227 | faixa_etaria | idade_controlada | True |
| categorical__possui_telefone_residencial_Y | -0.3887877242950793 | 0.3887877242950793 | possui_telefone_residencial | operacional | False |
| categorical__possui_telefone_residencial_N | 0.3789331044390784 | 0.3789331044390784 | possui_telefone_residencial | operacional | False |
| flags__renda_mensal_regular_acima_p99 | -0.3635998457425691 | 0.3635998457425691 | renda_mensal_regular | socioeconomica | False |
| categorical__faixa_etaria_25-34 | 0.3019683556970753 | 0.3019683556970753 | faixa_etaria | idade_controlada | True |
| categorical__profissao_13.0 | -0.26821190988355564 | 0.26821190988355564 | profissao | socioeconomica | False |
| categorical__produto_solicitado_7 | 0.2565269024413166 | 0.2565269024413166 | produto_solicitado | operacional | False |
| categorical__dia_vencimento_25 | 0.2343494490040471 | 0.2343494490040471 | dia_vencimento | operacional | False |
| categorical__tipo_residencia_2.0 | 0.23152189170080567 | 0.23152189170080567 | tipo_residencia | perfil_residencial_familiar | False |
| categorical__profissao_7.0 | 0.23146131462133362 | 0.23146131462133362 | profissao | socioeconomica | False |
| categorical__profissao_companheiro_2.0 | -0.21669730282861108 | 0.21669730282861108 | profissao_companheiro | socioeconomica | False |
| categorical__profissao_8.0 | 0.20200334418169588 | 0.20200334418169588 | profissao | socioeconomica | False |
| categorical__grau_instrucao_companheiro_0.0 | 0.19586980172886312 | 0.19586980172886312 | grau_instrucao_companheiro | socioeconomica | False |
| categorical__produto_solicitado_2 | -0.18422959279525342 | 0.18422959279525342 | produto_solicitado | operacional | False |
| categorical__dia_vencimento_5 | -0.17952816073770156 | 0.17952816073770156 | dia_vencimento | operacional | False |
| flags__valor_patrimonio_pessoal_acima_p99 | -0.17565509145319091 | 0.17565509145319091 | valor_patrimonio_pessoal | socioeconomica | False |
| categorical__tipo_residencia_MISSING | -0.15674465716028363 | 0.15674465716028363 | tipo_residencia | perfil_residencial_familiar | False |
| categorical__grau_instrucao_companheiro_MISSING | 0.15283192242510762 | 0.15283192242510762 | grau_instrucao_companheiro | socioeconomica | False |

### Coeficientes por Grupo Etico

| grupo_etico | asterisco_performance | n_features | soma_abs_coeficiente | media_abs_coeficiente |
| --- | --- | --- | --- | --- |
| socioeconomica | False | 66 | 4.945834639805629 | 0.07493688848190348 |
| operacional | False | 30 | 2.966741755939444 | 0.09889139186464813 |
| idade_controlada | True | 7 | 2.0064069033545406 | 0.28662955762207726 |
| perfil_residencial_familiar | False | 21 | 1.735375594920796 | 0.08263693309146648 |
| geografia_agregada | True | 5 | 0.540818033856676 | 0.10816360677133521 |
| estabilidade_mobilidade | True | 5 | 0.3648483771293387 | 0.07296967542586774 |

### Features com Asterisco entre os maiores coeficientes

| feature | coeficiente_medio_cv | abs_coeficiente_medio_cv | variavel_original | grupo_etico |
| --- | --- | --- | --- | --- |
| categorical__faixa_etaria_18-24 | 0.48926692019230184 | 0.48926692019230184 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_55-64 | -0.48404698535800517 | 0.48404698535800517 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_65+ | -0.39504516875592227 | 0.39504516875592227 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_25-34 | 0.3019683556970753 | 0.3019683556970753 | faixa_etaria | idade_controlada |
| categorical__trabalha_onde_reside_sem_info | -0.1460537544171991 | 0.1460537544171991 | trabalha_onde_reside | estabilidade_mobilidade |
| categorical__regiao_reside_Sul | -0.1412548780831071 | 0.1412548780831071 | regiao_reside | geografia_agregada |
| categorical__regiao_reside_Norte | -0.13408144877305211 | 0.13408144877305211 | regiao_reside | geografia_agregada |
| categorical__faixa_etaria_<18 | 0.12923262866822266 | 0.12923262866822266 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_45-54 | -0.12903860749115637 | 0.12903860749115637 | faixa_etaria | idade_controlada |
| categorical__regiao_reside_Nordeste | 0.12518014181891482 | 0.12518014181891482 | regiao_reside | geografia_agregada |
| categorical__trabalha_onde_reside_nao | 0.12147863090135243 | 0.12147863090135243 | trabalha_onde_reside | estabilidade_mobilidade |
| categorical__regiao_reside_Centro-Oeste | 0.09421900967770823 | 0.09421900967770823 | regiao_reside | geografia_agregada |
| categorical__faixa_etaria_35-44 | 0.07780823719185696 | 0.07780823719185696 | faixa_etaria | idade_controlada |
| categorical__mora_onde_nasceu_nao | -0.04622505400330523 | 0.04622505400330523 | mora_onde_nasceu | estabilidade_mobilidade |
| categorical__regiao_reside_Sudeste | 0.04608255550389377 | 0.04608255550389377 | regiao_reside | geografia_agregada |

## Auditoria por Grupo

A auditoria cruza as predicoes out-of-fold com variaveis sensiveis/proxy mantidas fora do treinamento.

### Maiores diferencas absolutas de acuracia em relacao a media global

| variavel_auditoria | grupo | n | accuracy | taxa_real_inadimplencia | taxa_prevista_inadimplencia | recall_inadimplente | falso_positivo_pct | falso_negativo_pct | gap_abs_accuracy_vs_global |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| faixa_etaria | 65+ | 1906 | 0.66212 | 0.417629 | 0.273872 | 0.423367 | 0.166667 | 0.576633 | 0.07642000000000004 |
| estado_onde_nasceu | RO | 53 | 0.509434 | 0.566038 | 0.415094 | 0.433333 | 0.391304 | 0.566667 | 0.07626599999999994 |
| estado_onde_nasceu | TO | 82 | 0.52439 | 0.5 | 0.536585 | 0.560976 | 0.512195 | 0.439024 | 0.061309999999999976 |
| estado_onde_nasceu | MS | 199 | 0.527638 | 0.562814 | 0.623116 | 0.633929 | 0.609195 | 0.366071 | 0.05806199999999995 |
| faixa_etaria | 55-64 | 2303 | 0.638298 | 0.384281 | 0.158923 | 0.236158 | 0.110719 | 0.763842 | 0.052598000000000034 |
| estado_onde_nasceu | RS | 1919 | 0.633663 | 0.45753 | 0.336113 | 0.46697 | 0.225744 | 0.53303 | 0.04796299999999998 |
| estado_onde_nasceu | AP | 102 | 0.627451 | 0.470588 | 0.568627 | 0.708333 | 0.444444 | 0.291667 | 0.04175099999999998 |
| estado_onde_nasceu | MT | 375 | 0.544 | 0.501333 | 0.674667 | 0.718085 | 0.631016 | 0.281915 | 0.04169999999999996 |
| regiao_reside | Sul | 2851 | 0.624693 | 0.449667 | 0.336724 | 0.457098 | 0.238368 | 0.542902 | 0.038993000000000055 |
| estado_onde_nasceu | SE | 153 | 0.620915 | 0.535948 | 0.54902 | 0.658537 | 0.422535 | 0.341463 | 0.035214999999999996 |
| nacionalidade | 0 | 808 | 0.553218 | 0.498762 | 0.475248 | 0.528536 | 0.422222 | 0.471464 | 0.03248200000000001 |
| faixa_etaria | 35-44 | 5079 | 0.55444 | 0.512306 | 0.522741 | 0.575327 | 0.467501 | 0.424673 | 0.031259999999999954 |
| estado_onde_nasceu |   | 822 | 0.554745 | 0.495134 | 0.473236 | 0.528256 | 0.419277 | 0.471744 | 0.030954999999999955 |
| regiao_reside | Norte | 1573 | 0.556262 | 0.483153 | 0.457724 | 0.514474 | 0.404674 | 0.485526 | 0.029437999999999964 |
| estado_onde_nasceu | DF | 131 | 0.557252 | 0.549618 | 0.656489 | 0.694444 | 0.610169 | 0.305556 | 0.02844800000000003 |

## Graficos

- `graficos/fase4/regressao_logistica/matriz_confusao.png`
- `graficos/fase4/regressao_logistica/top_coeficientes.png`
- `graficos/fase4/regressao_logistica/acuracia_por_fold.png`

## Encaminhamento

- Este e um baseline linear inicial.
- A Fase 4 ainda deve comparar modelos nao lineares futuramente.
- `faixa_etaria`, `regiao_reside`, `mora_onde_nasceu` e `trabalha_onde_reside` continuam com asterisco de performance e devem ser reavaliadas em ablacoe/refining.
- O experimento sem geografia nao foi executado neste script, conforme decisao atual.
