# Fase 3 — Analise e Selecao de Atributos

## Objetivo

Analisar quais atributos contribuem para prever `inadimplente`, identificar redundancias e riscos de overfitting, e preparar conjuntos candidatos de features para a Fase 4.

A Fase 3 nao escolhe o modelo final. Ela produz evidencia tecnica e etica para que a modelagem compare alternativas com validacao cruzada.

## Entradas Utilizadas

- `artifacts/fase2_revisao/X_treino_balanceado.npz` (20.000 x 134)
- `artifacts/fase2_revisao/y_treino.csv`
- `artifacts/fase2_revisao/features_balanceadas.csv` (134 features)
- `artifacts/fase2_revisao/feature_metadata.csv`
- `artifacts/fase2_revisao/variaveis_auditoria.csv`

## 1. Analise de Frequencia e Variancia

0 features quase constantes detectadas (variancia < 1e-6).
44 features muito raras detectadas (presenca < 1% das amostras).

### Features quase constantes

_Nenhuma feature quase constante._

### Features muito raras

| feature | nonzero_pct | nonzero_count | max_category_freq_pct |
| --- | --- | --- | --- |
| numeric__meses_no_trabalho | 0.14 | 27 | 99.87 |
| numeric__meses_no_trabalho_log1p | 0.14 | 27 | 99.87 |
| categorical__tipo_endereco_2 | 0.64 | 127 | 99.37 |
| categorical__estado_civil_0 | 0.4 | 81 | 99.59 |
| categorical__tipo_residencia_3.0 | 0.24 | 48 | 99.76 |
| categorical__tipo_residencia_4.0 | 0.63 | 126 | 99.37 |
| categorical__possui_cartao_diners_1 | 0.16 | 32 | 99.84 |
| categorical__possui_cartao_amex_1 | 0.21 | 41 | 99.8 |
| categorical__possui_outros_cartoes_1 | 0.22 | 45 | 99.78 |
| categorical__profissao_1.0 | 0.01 | 1 | 100.0 |
| categorical__profissao_10.0 | 0.86 | 173 | 99.13 |
| categorical__profissao_12.0 | 0.96 | 192 | 99.04 |
| categorical__profissao_13.0 | 0.62 | 125 | 99.38 |
| categorical__profissao_14.0 | 0.03 | 6 | 99.97 |
| categorical__profissao_15.0 | 0.12 | 25 | 99.88 |
| categorical__profissao_16.0 | 0.63 | 126 | 99.37 |
| categorical__profissao_17.0 | 0.08 | 16 | 99.92 |
| categorical__profissao_3.0 | 0.03 | 7 | 99.97 |
| categorical__profissao_4.0 | 0.07 | 13 | 99.94 |
| categorical__profissao_5.0 | 0.01 | 1 | 100.0 |

## 2. Ranking Estatistico

### Top 20 Features por Importancia (ExtraTrees)

| feature | tree_importance | mutual_info | chi2_score | tree_rank | mi_rank | chi2_rank |
| --- | --- | --- | --- | --- | --- | --- |
| categorical__possui_telefone_residencial_N | 0.03153344 | 0.00328 | 107.6166 | 1 | 8 | 2 |
| categorical__faixa_etaria_55-64 | 0.03104688 | 0.003513 | 123.3561 | 2 | 7 | 1 |
| categorical__possui_telefone_residencial_Y | 0.03021616 | 0.00328 | 23.0336 | 3 | 8 | 12 |
| numeric__meses_na_residencia_log1p | 0.02375367 | 0.002968 | 1.0462 | 4 | 10 | 71 |
| categorical__faixa_etaria_25-34 | 0.02261494 | 0.002004 | 60.9698 | 5 | 16 | 6 |
| categorical__regiao_reside_Nordeste | 0.02259199 | 0.000519 | 12.5554 | 6 | 25 | 19 |
| categorical__dia_vencimento_10 | 0.02229933 | 0.001759 | 42.7222 | 7 | 17 | 9 |
| categorical__dia_vencimento_25 | 0.02126655 | 0.002373 | 79.9641 | 8 | 13 | 5 |
| categorical__estado_civil_1 | 0.02039856 | 0.002112 | 56.8923 | 9 | 15 | 7 |
| categorical__faixa_etaria_18-24 | 0.02031796 | 0.002302 | 81.8301 | 10 | 14 | 4 |
| numeric__qtde_dependentes_log1p | 0.02000807 | 0.000632 | 0.9821 | 11 | 22 | 80 |
| categorical__faixa_etaria_65+ | 0.01998175 | 0.001435 | 51.7293 | 12 | 18 | 8 |
| categorical__ocupacao_1.0 | 0.01970102 | 0.002502 | 84.0318 | 13 | 12 | 3 |
| categorical__profissao_9.0 | 0.01954876 | 1.7e-05 | 0.2684 | 14 | 96 | 108 |
| categorical__regiao_reside_Sudeste | 0.01936564 | 2.7e-05 | 0.7615 | 15 | 89 | 86 |
| numeric__meses_na_residencia | 0.01909438 | 0.002968 | 1.0322 | 16 | 10 | 72 |
| categorical__faixa_etaria_45-54 | 0.01903645 | 0.000467 | 15.1023 | 17 | 27 | 18 |
| categorical__faixa_etaria_35-44 | 0.01865774 | 0.000103 | 3.0764 | 18 | 63 | 47 |
| categorical__estado_civil_2 | 0.01837523 | 0.000849 | 16.8263 | 19 | 20 | 16 |
| numeric__renda_mensal_regular_log1p | 0.01808719 | 0.102707 | 0.0284 | 20 | 1 | 124 |

## 3. Ranking de Variaveis Originais (Agregado)

| variavel_original | tree_importance_total | mutual_info_total | chi2_total | n_features | grupo_etico | asterisco | rank_medio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| faixa_etaria | 0.13167109999999999 | 0.009951 | 340.564 | 7 | idade_controlada | True | 1.67 |
| dia_vencimento | 0.08568802 | 0.005285 | 162.847 | 6 | operacional | False | 3.67 |
| possui_telefone_residencial | 0.0617496 | 0.00656 | 130.6502 | 2 | operacional | False | 4.33 |
| estado_civil | 0.05789039 | 0.004128 | 117.1805 | 8 | perfil_residencial_familiar | False | 6.0 |
| ocupacao | 0.07652965 | 0.003218 | 106.4092 | 7 | socioeconomica | False | 6.0 |
| regiao_reside | 0.07871961999999999 | 0.001569 | 48.754400000000004 | 5 | geografia_agregada | True | 6.67 |
| profissao | 0.05254208 | 0.001327 | 49.8657 | 19 | socioeconomica | False | 8.0 |
| renda_mensal_regular | 0.03138305 | 0.205708 | 11.551 | 3 | socioeconomica | False | 8.33 |
| tipo_residencia | 0.03644344 | 0.001019 | 25.025599999999997 | 7 | perfil_residencial_familiar | False | 10.33 |
| meses_na_residencia | 0.04402155 | 0.006035 | 6.0092 | 3 | perfil_residencial_familiar | False | 10.67 |
| profissao_companheiro | 0.02895022 | 0.000963 | 34.43 | 15 | socioeconomica | False | 11.67 |
| valor_patrimonio_pessoal | 0.00854113 | 0.007759 | 8.6752 | 3 | socioeconomica | False | 14.0 |
| produto_solicitado | 0.02785547 | 0.000597 | 18.672 | 3 | operacional | False | 14.33 |
| qtde_dependentes | 0.03619417 | 0.0012749999999999999 | 1.67 | 3 | perfil_residencial_familiar | False | 14.67 |
| trabalha_onde_reside | 0.023141349999999998 | 0.000844 | 18.456 | 3 | estabilidade_mobilidade | True | 15.0 |

## 4. Importancia por Grupo Etico

| grupo_etico | tree_importance_pct | mutual_info_pct | n_features | pct_com_asterisco |
| --- | --- | --- | --- | --- |
| socioeconomica | 28.16 | 86.22 | 66 | 0.0 |
| operacional | 27.96 | 4.82 | 30 | 0.0 |
| perfil_residencial_familiar | 17.45 | 4.47 | 21 | 0.0 |
| idade_controlada | 13.17 | 3.57 | 7 | 100.0 |
| geografia_agregada | 7.87 | 0.56 | 5 | 100.0 |
| estabilidade_mobilidade | 5.39 | 0.37 | 5 | 100.0 |

## 5. Alertas de Performance e Etica

- ALERTA: variavel com asterisco `faixa_etaria` aparece no top 25% (rank medio = 1.7). Requer teste de ablacao na Fase 4.
- ALERTA: variavel com asterisco `regiao_reside` aparece no top 25% (rank medio = 6.7). Requer teste de ablacao na Fase 4.

## 6. Conjuntos Candidatos para a Fase 4

| Conjunto | Features/Registros |
| --- | --- |
| `variaveis_auditoria_referencia` | 20000 |
| `features_sem_sensiveis` | 134 |
| `features_sem_sensiveis_sem_geografia` | 124 |
| `features_balanceadas` | 134 |

### Descricao dos conjuntos

- **variaveis_auditoria_referencia**: tabela separada com variaveis sensiveis e proxies, alinhada por `id_solicitante`, apenas para auditoria de vies.
- **features_sem_sensiveis**: conjunto balanceado completo (sensiveis ja foram removidas na Fase 2 revisada).
- **features_sem_sensiveis_sem_geografia**: remove todas as features de geografia agregada e estabilidade/mobilidade.
- **features_balanceadas**: conjunto recomendado como candidato principal, incluindo todas as features aprovadas.

## 7. Graficos Gerados

- `graficos/fase3/top_features_importancia.png`
- `graficos/fase3/top_variaveis_originais.png`
- `graficos/fase3/importancia_por_grupo_etico.png`
- `graficos/fase3/cardinalidade_vs_importancia.png`
- `graficos/fase3/comparacao_conjuntos_candidatos.png`

## 8. Riscos e Cuidados Identificados

| Risco | Mitigacao |
| --- | --- |
| Overfitting por localidade granular | Localidades granulares ja foram removidas na Fase 2 revisada. |
| Discriminacao direta por sensiveis | `sexo`, `nacionalidade` e `estado_onde_nasceu` estao apenas em tabela de auditoria. |
| Discriminacao indireta por geografia | `regiao_reside` e a unica geografia direta; testar ablacao sem geografia na Fase 4. |
| Idade dominar decisoes | Usamos `faixa_etaria` em vez de idade bruta. |
| Importancia de arvore favorecer alta cardinalidade | Agregamos por variavel original e comparamos com metodos estatisticos. |
| Ranking tecnico conflitar com criterio etico | Alertas gerados automaticamente; priorizar conjunto balanceado se perda for aceitavel. |

## 9. Encaminhamento para a Fase 4

A Fase 4 deve:

1. usar `features_balanceadas` como conjunto principal;
2. comparar com `features_sem_sensiveis_sem_geografia` para medir dependencia de geografia;
3. usar `variaveis_auditoria_referencia` para cruzar erros do modelo com grupos sensiveis;
4. executar testes de ablacao conforme `docs/ASTERISCOS_DE_PERFORMANCE.md`;
5. definir o criterio numerico de baixa perda de performance com resultados reais de validacao cruzada.

### Testes de ablacao planejados

1. Modelo com `features_balanceadas` (completo menos sensiveis diretas);
2. Modelo sem geografia (`features_sem_sensiveis_sem_geografia`);
3. Modelo balanceado com geografia agregada (= `features_balanceadas`);
4. Comparacao de metricas: acuracia media, desvio padrao entre folds, estabilidade dos rankings.
