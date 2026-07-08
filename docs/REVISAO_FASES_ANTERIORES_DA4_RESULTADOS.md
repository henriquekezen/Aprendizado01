# Revisao das Fases Anteriores - Resultados

## Objetivo

Executar uma revisao diagnostica antes de avancar para modelos mais robustos. O foco foi verificar sanidade tecnica, impacto das decisoes de features, comportamento dos asteriscos de performance e auditoria dos erros ja observados.

## 1. Sanidade Tecnica

Checks com falha: `0`

_Nenhuma falha de sanidade detectada._

## 2. Comparacao de Conjuntos

Foram comparados:

- `balanceado`: conjunto principal atual;
- `sem_geografia`: conjunto sem geografia agregada e estabilidade/mobilidade;
- `fase2_original_diagnostico`: matriz antiga da Fase 2, apenas para medir teto tecnico bruto. Nao e candidata final.

### Acuracia por conjunto e modelo

| experimento | modelo | n_features | diagnostico_apenas | media | desvio_padrao | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fase2_original_diagnostico | logistica | 1853 | True | 0.60515 | 0.010663 | 0.59475 | 0.62075 |
| balanceado | logistica | 134 | False | 0.5857 | 0.011695 | 0.57325 | 0.6005 |
| sem_geografia | logistica | 124 | False | 0.5839 | 0.009402 | 0.57575 | 0.59775 |
| fase2_original_diagnostico | random_forest | 1853 | True | 0.59725 | 0.009937 | 0.585 | 0.6075 |
| balanceado | random_forest | 134 | False | 0.58625 | 0.009766 | 0.5765 | 0.5975 |
| sem_geografia | random_forest | 124 | False | 0.5857 | 0.008982 | 0.57825 | 0.599 |

Melhor acuracia entre conjuntos atuais: `0.58625`  
Melhor acuracia diagnostica da Fase 2 original: `0.60515`  
Diferenca diagnostica antiga vs atual: `0.0189`

## 3. Ablacao dos Asteriscos

Ablacao feita com regressao logistica para medir impacto rapido das variaveis marcadas.

| experimento | n_features | variaveis_removidas | media | desvio_padrao | delta_accuracy_vs_balanceado |
| --- | --- | --- | --- | --- | --- |
| balanceado | 134 | nenhuma | 0.5857 | 0.011695 | 0.0 |
| sem_regiao_reside | 129 | regiao_reside | 0.58525 | 0.008709 | -0.00045 |
| sem_estabilidade | 129 | mora_onde_nasceu,trabalha_onde_reside | 0.5847 | 0.010951 | -0.001 |
| sem_faixa_etaria | 127 | faixa_etaria | 0.57085 | 0.010263 | -0.01485 |
| sem_todos_asteriscos | 117 | faixa_etaria,mora_onde_nasceu,regiao_reside,trabalha_onde_reside | 0.5704 | 0.008007 | -0.0153 |

## 4. Idade Bruta vs Faixa Etaria

Comparacao feita com regressao logistica e os mesmos 5 folds:

| experimento | descricao | n_features | media | desvio_padrao | delta_accuracy_vs_faixa_etaria |
| --- | --- | --- | --- | --- | --- |
| com_idade_bruta | remove faixa_etaria e adiciona idade bruta escalada dentro do fold | 128 | 0.58645 | 0.013357 | 0.00075 |
| com_faixa_etaria | features balanceadas atuais | 134 | 0.5857 | 0.011695 | 0.0 |
| sem_idade | remove faixa_etaria | 127 | 0.57085 | 0.010263 | -0.01485 |

Leitura:

- `com_faixa_etaria` e a decisao atual da Fase 2.1;
- `sem_idade` remove qualquer representacao direta de idade;
- `com_idade_bruta` remove `faixa_etaria` e adiciona idade numerica escalada dentro de cada fold.

## 5. Auditoria Comparativa

Resumo dos maiores gaps de acuracia por variavel de auditoria, considerando apenas grupos com pelo menos 50 registros.

| modelo | variavel_auditoria | pior_grupo_n_min_50 | n | accuracy_grupo | accuracy_global | gap_abs_accuracy | taxa_real_inadimplencia | taxa_prevista_inadimplencia |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| regressao_logistica | estado_onde_nasceu | RO | 53 | 0.509434 | 0.5857 | 0.076266 | 0.566038 | 0.415094 |
| regressao_logistica | faixa_etaria | 65+ | 1906 | 0.66212 | 0.5857 | 0.07642 | 0.417629 | 0.273872 |
| regressao_logistica | mora_onde_nasceu | nao | 4859 | 0.583865 | 0.5857 | 0.001835 | 0.488372 | 0.479317 |
| regressao_logistica | nacionalidade | 0 | 808 | 0.553218 | 0.5857 | 0.032482 | 0.498762 | 0.475248 |
| regressao_logistica | regiao_reside | Sul | 2851 | 0.624693 | 0.5857 | 0.038993 | 0.449667 | 0.336724 |
| regressao_logistica | sexo | M | 7722 | 0.570189 | 0.5857 | 0.015511 | 0.518519 | 0.487827 |
| regressao_logistica | trabalha_onde_reside | sim | 6294 | 0.568478 | 0.5857 | 0.017222 | 0.519225 | 0.576422 |
| random_forest | estado_onde_nasceu | AP | 102 | 0.656863 | 0.58585 | 0.071013 | 0.470588 | 0.558824 |
| random_forest | faixa_etaria | 65+ | 1906 | 0.666842 | 0.58585 | 0.080992 | 0.417629 | 0.337356 |
| random_forest | mora_onde_nasceu | nao | 4859 | 0.58119 | 0.58585 | 0.00466 | 0.488372 | 0.495575 |
| random_forest | nacionalidade | 0 | 808 | 0.543317 | 0.58585 | 0.042533 | 0.498762 | 0.490099 |
| random_forest | regiao_reside | Sul | 2851 | 0.628201 | 0.58585 | 0.042351 | 0.449667 | 0.440547 |
| random_forest | sexo | M | 7722 | 0.577182 | 0.58585 | 0.008668 | 0.518519 | 0.516317 |
| random_forest | trabalha_onde_reside | nao | 133 | 0.541353 | 0.58585 | 0.044497 | 0.586466 | 0.699248 |

## 6. Features Raras

Features muito raras encontradas pela Fase 3: `44`

| feature | variavel_original | grupo_etico | nonzero_pct | nonzero_count | asterisco_performance |
| --- | --- | --- | --- | --- | --- |
| categorical__trabalha_onde_reside_nao | trabalha_onde_reside | estabilidade_mobilidade | 0.665 | 133 | True |
| categorical__faixa_etaria_<18 | faixa_etaria | idade_controlada | 0.04 | 8 | True |
| categorical__possui_cartao_amex_1 | possui_cartao_amex | operacional | 0.205 | 41 | False |
| categorical__possui_cartao_diners_1 | possui_cartao_diners | operacional | 0.16 | 32 | False |
| categorical__possui_outros_cartoes_1 | possui_outros_cartoes | operacional | 0.225 | 45 | False |
| categorical__tipo_endereco_2 | tipo_endereco | operacional | 0.635 | 127 | False |
| categorical__estado_civil_0 | estado_civil | perfil_residencial_familiar | 0.405 | 81 | False |
| flags__meses_na_residencia_acima_p99 | meses_na_residencia | perfil_residencial_familiar | 0.795 | 159 | False |
| flags__qtde_dependentes_acima_p99 | qtde_dependentes | perfil_residencial_familiar | 0.585 | 117 | False |
| categorical__tipo_residencia_3.0 | tipo_residencia | perfil_residencial_familiar | 0.24 | 48 | False |
| categorical__tipo_residencia_4.0 | tipo_residencia | perfil_residencial_familiar | 0.63 | 126 | False |
| categorical__grau_instrucao_companheiro_1.0 | grau_instrucao_companheiro | socioeconomica | 0.11 | 22 | False |
| categorical__grau_instrucao_companheiro_2.0 | grau_instrucao_companheiro | socioeconomica | 0.66 | 132 | False |
| categorical__grau_instrucao_companheiro_5.0 | grau_instrucao_companheiro | socioeconomica | 0.06 | 12 | False |
| flags__meses_no_trabalho_acima_p99 | meses_no_trabalho | socioeconomica | 0.135 | 27 | False |
| numeric__meses_no_trabalho | meses_no_trabalho | socioeconomica | 0.135 | 27 | False |
| numeric__meses_no_trabalho_log1p | meses_no_trabalho | socioeconomica | 0.135 | 27 | False |
| categorical__ocupacao_3.0 | ocupacao | socioeconomica | 0.68 | 136 | False |
| categorical__profissao_1.0 | profissao | socioeconomica | 0.005 | 1 | False |
| categorical__profissao_10.0 | profissao | socioeconomica | 0.865 | 173 | False |
| categorical__profissao_12.0 | profissao | socioeconomica | 0.96 | 192 | False |
| categorical__profissao_13.0 | profissao | socioeconomica | 0.625 | 125 | False |
| categorical__profissao_14.0 | profissao | socioeconomica | 0.03 | 6 | False |
| categorical__profissao_15.0 | profissao | socioeconomica | 0.125 | 25 | False |
| categorical__profissao_16.0 | profissao | socioeconomica | 0.63 | 126 | False |
| categorical__profissao_17.0 | profissao | socioeconomica | 0.08 | 16 | False |
| categorical__profissao_3.0 | profissao | socioeconomica | 0.035 | 7 | False |
| categorical__profissao_4.0 | profissao | socioeconomica | 0.065 | 13 | False |
| categorical__profissao_5.0 | profissao | socioeconomica | 0.005 | 1 | False |
| categorical__profissao_6.0 | profissao | socioeconomica | 0.235 | 47 | False |

## 7. Leitura

- A revisao de sanidade nao encontrou desalinhamento evidente entre `X`, `y`, folds e features.
- A comparacao com a matriz original da Fase 2 mede apenas teto bruto; qualquer ganho ali precisa ser tratado como diagnostico, pois a matriz antiga inclui variaveis que foram removidas por razoes eticas e de overfitting.
- A ablacoe dos asteriscos indica se `faixa_etaria`, `regiao_reside` e estabilidade/mobilidade devem continuar no conjunto principal ou virar experimento separado.
- A comparacao idade bruta vs faixa etaria mede se a decisao de discretizar idade custou performance.
- Se o conjunto antigo nao superar muito o atual, a melhor estrategia e seguir para boosting.
- Se o conjunto antigo superar muito o atual, precisamos discutir explicitamente o custo de performance das decisoes eticas antes de qualquer revisao.

## 8. Recomendacao

A decisao final deve considerar:

1. se houve falha de sanidade;
2. se a matriz antiga trouxe ganho diagnostico grande;
3. se remover asteriscos derrubou pouco ou muito a acuracia;
4. se idade bruta e melhor, pior ou equivalente a faixa etaria;
5. se a auditoria mostrou gaps graves entre grupos.

Com base nesses pontos, decidimos se seguimos para LightGBM/XGBoost ou se ajustamos a Fase 2.1 antes.
