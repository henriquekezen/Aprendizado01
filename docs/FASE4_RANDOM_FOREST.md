# Fase 4 - Random Forest

## Objetivo

Treinar o segundo baseline da Fase 4 usando Random Forest, mantendo a mesma validacao cruzada estratificada em 5 blocos usada na regressao logistica. Cada registro e testado exatamente uma vez nas predicoes out-of-fold.

## Entradas

- `artifacts/fase2_revisao/X_treino_balanceado.npz`
- `artifacts/fase2_revisao/y_treino.csv`
- `artifacts/fase3/features_balanceadas.csv`
- `artifacts/fase2_revisao/feature_metadata.csv`
- `artifacts/fase3/variaveis_auditoria_referencia.csv`

## Configuracao

- Modelo: `RandomForestClassifier`
- Arvores: `500`
- `min_samples_leaf=5`
- `min_samples_split=10`
- `max_features="sqrt"`
- Folds: `5`
- `random_state=42`
- Conjunto usado: `balanceado`

Variaveis sensiveis diretas nao entram no modelo. Elas foram usadas apenas para auditoria posterior das predicoes.

## Resultado Geral

Acuracia media: `0.58585`  
Desvio padrao da acuracia: `0.009571`

### Metricas por Fold

| experimento | fold | train_size | test_size | accuracy | precision | recall | f1 | roc_auc | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanceado | 1 | 16000 | 4000 | 0.59225 | 0.584131 | 0.6405 | 0.611018 | 0.628414 | 1088 | 912 | 719 | 1281 |
| balanceado | 2 | 16000 | 4000 | 0.5995 | 0.593078 | 0.634 | 0.612856 | 0.641273 | 1130 | 870 | 732 | 1268 |
| balanceado | 3 | 16000 | 4000 | 0.5785 | 0.573571 | 0.612 | 0.592163 | 0.607628 | 1090 | 910 | 776 | 1224 |
| balanceado | 4 | 16000 | 4000 | 0.578 | 0.574784 | 0.5995 | 0.586882 | 0.61842 | 1113 | 887 | 801 | 1199 |
| balanceado | 5 | 16000 | 4000 | 0.581 | 0.574244 | 0.6265 | 0.599235 | 0.61444 | 1071 | 929 | 747 | 1253 |

### Resumo das Metricas

| experimento | metrica | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- |
| balanceado | accuracy | 0.58585 | 0.009571 | 0.578 | 0.5995 |
| balanceado | precision | 0.579962 | 0.008511 | 0.573571 | 0.593078 |
| balanceado | recall | 0.6225 | 0.01667 | 0.5995 | 0.6405 |
| balanceado | f1 | 0.600431 | 0.0114 | 0.586882 | 0.612856 |
| balanceado | roc_auc | 0.622035 | 0.013125 | 0.607628 | 0.641273 |

## Matriz de Confusao Agregada

| Real \ Predito | Bom pagador | Inadimplente |
| --- | --- | --- |
| Bom pagador | 5492 | 4508 |
| Inadimplente | 3775 | 6225 |

## Importancias

As importancias sao medias das importancias aprendidas nos 5 folds. Elas indicam uso pelo modelo, nao causalidade.

### Top 20 Features por Importancia

| feature | importancia_media_cv | variavel_original | grupo_etico | asterisco_performance |
| --- | --- | --- | --- | --- |
| numeric__renda_mensal_regular | 0.0904995509946787 | renda_mensal_regular | socioeconomica | False |
| numeric__renda_mensal_regular_log1p | 0.09042144092644197 | renda_mensal_regular | socioeconomica | False |
| numeric__meses_na_residencia_log1p | 0.06515775889630829 | meses_na_residencia | perfil_residencial_familiar | False |
| numeric__meses_na_residencia | 0.06500222615994074 | meses_na_residencia | perfil_residencial_familiar | False |
| numeric__qtde_dependentes_log1p | 0.02519308798445911 | qtde_dependentes | perfil_residencial_familiar | False |
| numeric__qtde_dependentes | 0.02474346239664388 | qtde_dependentes | perfil_residencial_familiar | False |
| categorical__possui_telefone_residencial_N | 0.018920274067447392 | possui_telefone_residencial | operacional | False |
| categorical__possui_telefone_residencial_Y | 0.018506286465749474 | possui_telefone_residencial | operacional | False |
| categorical__faixa_etaria_55-64 | 0.018470433625553624 | faixa_etaria | idade_controlada | True |
| categorical__dia_vencimento_10 | 0.01706187854483741 | dia_vencimento | operacional | False |
| categorical__regiao_reside_Nordeste | 0.0170063842339784 | regiao_reside | geografia_agregada | True |
| categorical__faixa_etaria_25-34 | 0.016251968622996806 | faixa_etaria | idade_controlada | True |
| categorical__estado_civil_1 | 0.015133347837825018 | estado_civil | perfil_residencial_familiar | False |
| categorical__profissao_9.0 | 0.014634429885803166 | profissao | socioeconomica | False |
| categorical__estado_civil_2 | 0.014554903455052295 | estado_civil | perfil_residencial_familiar | False |
| categorical__regiao_reside_Sudeste | 0.014276317466582278 | regiao_reside | geografia_agregada | True |
| categorical__dia_vencimento_25 | 0.014019925192440785 | dia_vencimento | operacional | False |
| categorical__faixa_etaria_18-24 | 0.01355030083772745 | faixa_etaria | idade_controlada | True |
| categorical__faixa_etaria_35-44 | 0.013154970610997446 | faixa_etaria | idade_controlada | True |
| categorical__faixa_etaria_45-54 | 0.012758038835551443 | faixa_etaria | idade_controlada | True |

### Top 15 Variaveis Originais

| variavel_original | grupo_etico | asterisco_performance | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- | --- |
| renda_mensal_regular | socioeconomica | False | 3 | 0.18142974308975507 | 0.060476581029918354 |
| meses_na_residencia | perfil_residencial_familiar | False | 3 | 0.13062905312092954 | 0.043543017706976515 |
| faixa_etaria | idade_controlada | True | 7 | 0.08594842183929584 | 0.012278345977042263 |
| dia_vencimento | operacional | False | 6 | 0.06162263377799101 | 0.010270438962998502 |
| regiao_reside | geografia_agregada | True | 5 | 0.05465142824689271 | 0.010930285649378542 |
| ocupacao | socioeconomica | False | 7 | 0.05371344993412435 | 0.007673349990589193 |
| qtde_dependentes | perfil_residencial_familiar | False | 3 | 0.05011816109536609 | 0.016706053698455365 |
| estado_civil | perfil_residencial_familiar | False | 8 | 0.041942823030532005 | 0.005242852878816501 |
| profissao | socioeconomica | False | 19 | 0.03798737118840048 | 0.0019993353257052883 |
| possui_telefone_residencial | operacional | False | 2 | 0.037426560533196866 | 0.018713280266598433 |
| tipo_residencia | perfil_residencial_familiar | False | 7 | 0.02416754531676078 | 0.0034525064738229684 |
| mora_onde_nasceu | estabilidade_mobilidade | True | 2 | 0.022450453058091575 | 0.011225226529045788 |
| vinculo_formal_com_empresa | socioeconomica | False | 2 | 0.022227529743475333 | 0.011113764871737666 |
| profissao_companheiro | socioeconomica | False | 15 | 0.02129340946865456 | 0.0014195606312436373 |
| possui_telefone_trabalho | operacional | False | 2 | 0.018952031804797077 | 0.009476015902398539 |

### Importancia por Grupo Etico

| grupo_etico | asterisco_performance | n_features | importancia_total | importancia_media |
| --- | --- | --- | --- | --- |
| socioeconomica | False | 66 | 0.3792120636232666 | 0.005745637327625251 |
| perfil_residencial_familiar | False | 21 | 0.24685758256358842 | 0.011755122979218496 |
| operacional | False | 30 | 0.1924977162753252 | 0.00641659054251084 |
| idade_controlada | True | 7 | 0.08594842183929584 | 0.012278345977042263 |
| geografia_agregada | True | 5 | 0.05465142824689271 | 0.010930285649378542 |
| estabilidade_mobilidade | True | 5 | 0.04083278745163125 | 0.00816655749032625 |

### Features com Asterisco entre as maiores importancias

| feature | importancia_media_cv | variavel_original | grupo_etico |
| --- | --- | --- | --- |
| categorical__faixa_etaria_55-64 | 0.018470433625553624 | faixa_etaria | idade_controlada |
| categorical__regiao_reside_Nordeste | 0.0170063842339784 | regiao_reside | geografia_agregada |
| categorical__faixa_etaria_25-34 | 0.016251968622996806 | faixa_etaria | idade_controlada |
| categorical__regiao_reside_Sudeste | 0.014276317466582278 | regiao_reside | geografia_agregada |
| categorical__faixa_etaria_18-24 | 0.01355030083772745 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_35-44 | 0.013154970610997446 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_45-54 | 0.012758038835551443 | faixa_etaria | idade_controlada |
| categorical__faixa_etaria_65+ | 0.011756368550782641 | faixa_etaria | idade_controlada |
| categorical__mora_onde_nasceu_nao | 0.011345433398755782 | mora_onde_nasceu | estabilidade_mobilidade |
| categorical__mora_onde_nasceu_sim | 0.011105019659335792 | mora_onde_nasceu | estabilidade_mobilidade |
| categorical__regiao_reside_Sul | 0.010961043817034272 | regiao_reside | geografia_agregada |
| categorical__trabalha_onde_reside_sim | 0.00898685657022565 | trabalha_onde_reside | estabilidade_mobilidade |
| categorical__trabalha_onde_reside_sem_info | 0.008982941996850726 | trabalha_onde_reside | estabilidade_mobilidade |
| categorical__regiao_reside_Centro-Oeste | 0.00630607641284156 | regiao_reside | geografia_agregada |
| categorical__regiao_reside_Norte | 0.006101606316456198 | regiao_reside | geografia_agregada |

## Auditoria por Grupo

A auditoria cruza as predicoes out-of-fold com variaveis sensiveis/proxy mantidas fora do treinamento.

### Maiores diferencas absolutas de acuracia em relacao a media global

| variavel_auditoria | grupo | n | accuracy | taxa_real_inadimplencia | taxa_prevista_inadimplencia | recall_inadimplente | falso_positivo_pct | falso_negativo_pct | gap_abs_accuracy_vs_global |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| faixa_etaria | 65+ | 1906 | 0.666842 | 0.417629 | 0.337356 | 0.505025 | 0.217117 | 0.494975 | 0.08099200000000006 |
| estado_onde_nasceu | AP | 102 | 0.656863 | 0.470588 | 0.558824 | 0.729167 | 0.407407 | 0.270833 | 0.07101299999999999 |
| estado_onde_nasceu | MS | 199 | 0.527638 | 0.562814 | 0.643216 | 0.651786 | 0.632184 | 0.348214 | 0.05821199999999993 |
| faixa_etaria | 55-64 | 2303 | 0.641337 | 0.384281 | 0.227964 | 0.329944 | 0.164316 | 0.670056 | 0.055487000000000064 |
| estado_onde_nasceu | RS | 1919 | 0.640438 | 0.45753 | 0.445023 | 0.593394 | 0.319885 | 0.406606 | 0.05458799999999997 |
| estado_onde_nasceu | GO | 460 | 0.53913 | 0.506522 | 0.615217 | 0.652361 | 0.577093 | 0.347639 | 0.046719999999999984 |
| trabalha_onde_reside | nao | 133 | 0.541353 | 0.586466 | 0.699248 | 0.705128 | 0.690909 | 0.294872 | 0.04449700000000001 |
| nacionalidade | 0 | 808 | 0.543317 | 0.498762 | 0.490099 | 0.533499 | 0.446914 | 0.466501 | 0.04253299999999993 |
| regiao_reside | Sul | 2851 | 0.628201 | 0.449667 | 0.440547 | 0.576443 | 0.329509 | 0.423557 | 0.04235100000000003 |
| estado_onde_nasceu |   | 822 | 0.543796 | 0.495134 | 0.486618 | 0.530713 | 0.443373 | 0.469287 | 0.042054000000000036 |
| estado_onde_nasceu | MT | 375 | 0.546667 | 0.501333 | 0.629333 | 0.675532 | 0.582888 | 0.324468 | 0.03918299999999997 |
| estado_onde_nasceu | SC | 271 | 0.623616 | 0.394834 | 0.416974 | 0.551402 | 0.329268 | 0.448598 | 0.037765999999999966 |
| estado_onde_nasceu | TO | 82 | 0.54878 | 0.5 | 0.560976 | 0.609756 | 0.512195 | 0.390244 | 0.037069999999999936 |
| faixa_etaria | 25-34 | 4765 | 0.548793 | 0.556558 | 0.75341 | 0.771493 | 0.730715 | 0.228507 | 0.03705700000000001 |
| estado_onde_nasceu | PI | 284 | 0.549296 | 0.535211 | 0.570423 | 0.611842 | 0.522727 | 0.388158 | 0.036553999999999975 |

## Graficos

- `graficos/fase4/random_forest/matriz_confusao.png`
- `graficos/fase4/random_forest/top_importancias.png`
- `graficos/fase4/random_forest/acuracia_por_fold.png`

## Encaminhamento

- Este baseline testa um modelo nao linear, mais adequado que regressao logistica para interacoes entre variaveis.
- O experimento sem geografia nao foi executado neste script, conforme decisao atual.
- `faixa_etaria`, `regiao_reside`, `mora_onde_nasceu` e `trabalha_onde_reside` continuam com asterisco de performance e devem ser reavaliadas em ablacoe/refining.
