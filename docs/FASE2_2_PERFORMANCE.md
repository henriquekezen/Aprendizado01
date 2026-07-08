# Fase 2.2 - Pre-processamento Performance First

## Objetivo

Criar uma trilha de pre-processamento focada em performance, tomando a Fase 2.0 como base e adicionando variaveis derivadas antes da modelagem. Esta trilha pode usar variaveis sensiveis, geografia granular e proxies fortes; portanto, ela deve ser lida como experimento competitivo/diagnostico, nao como modelo etico final.

## Decisoes Tomadas

| Decisao | Escolha | Porque |
| --- | --- | --- |
| Base | CSV bruto com a politica da Fase 2.0 | Permite preservar todo o sinal bruto e criar novas colunas dentro do pipeline |
| Etica | Performance-first | Aceita sensiveis/proxies para medir teto competitivo, separado da trilha 2.1 |
| Engenharia financeira | `renda_total`, `renda_por_dependente`, proporcoes de renda/patrimonio | Captura capacidade financeira relativa, nao apenas valores absolutos |
| Contato | `sem_telefone`, `score_contato`, bins de telefone/email | Testa a hipotese de que disponibilidade de contato tem sinal preditivo |
| Idade | Mantem `idade`, adiciona `idade_clipped` e `faixa_idade` | Compara sinal bruto, sinal suavizado e sinal por faixa na mesma trilha competitiva |
| Geografia/estabilidade | Mantem geografia original e adiciona comparacoes de local/UF | Maximiza performance, mas deve ser auditado depois |
| Cartoes e contas | Soma tipos de cartao e contas totais | Agrega sinais financeiros dispersos em variaveis simples |
| Faltantes informativos | Flags de ausencia profissional, companheiro e residencia | Transforma ausencia de informacao em possivel sinal |

## Artefatos Gerados

- `artifacts/fase2_2_performance/preprocessador_performance.joblib`
- `artifacts/fase2_2_performance/X_treino_performance.npz`
- `artifacts/fase2_2_performance/y_treino.csv`
- `artifacts/fase2_2_performance/features_performance.csv`
- `artifacts/fase2_2_performance/feature_metadata.csv`
- `artifacts/fase2_2_performance/metadata.json`

## Features Criadas

| feature_criada |
| --- |
| renda_total |
| renda_por_dependente |
| tem_renda_extra |
| renda_extra_pct |
| tem_patrimonio |
| patrimonio_por_renda |
| renda_por_idade |
| idade_clipped |
| faixa_idade |
| tel_residencial_bin |
| tel_trabalho_bin |
| email_bin |
| sem_telefone |
| score_contato |
| local_residencia_trabalho_igual |
| trabalha_onde_reside |
| mora_onde_nasceu |
| qtde_tipos_cartao |
| tem_algum_cartao |
| contas_total |
| tem_conta_bancaria |
| tem_conta_especial |
| tempo_residencia_por_idade |
| sem_info_profissional |
| sem_info_companheiro |
| sem_info_residencia |

## Resumo Tecnico

| grupo | quantidade |
| --- | --- |
| numericas_originais | 9 |
| numericas_engenheiradas | 22 |
| categoricas_one_hot | 33 |
| features_log1p | 11 |
| flags_acima_p99 | 13 |
| features_processadas_finais | 1900 |

## Resumo Por Origem e Risco

| origem | grupo_risco_performance | features_processadas |
| --- | --- | --- |
| engenheirada_fase2_2 | demais_variaveis | 31 |
| engenheirada_fase2_2 | geografia_estabilidade | 7 |
| engenheirada_fase2_2 | idade_faixa | 7 |
| engenheirada_fase2_2 | idade_transformada | 2 |
| original_fase2_0 | geografia_granular | 1486 |
| original_fase2_0 | geografia_proxy | 186 |
| original_fase2_0 | demais_variaveis | 117 |
| original_fase2_0 | sensivel_direta | 35 |
| original_fase2_0 | geografia | 27 |
| original_fase2_0 | idade_bruta | 2 |

## Valores Faltantes Originais

| variavel | faltantes | faltantes_pct |
| --- | --- | --- |
| grau_instrucao_companheiro | 12860 | 64.3 |
| profissao_companheiro | 11514 | 57.57 |
| profissao | 3097 | 15.48 |
| ocupacao | 2978 | 14.89 |
| meses_na_residencia | 1450 | 7.25 |
| tipo_residencia | 536 | 2.68 |

## Outliers Sinalizados

| variavel | p99 | acima_p99 | max |
| --- | --- | --- | --- |
| idade | 80.0 | 198 | 106.0 |
| qtde_dependentes | 5.0 | 117 | 53.0 |
| meses_na_residencia | 45.0 | 159 | 228.0 |
| renda_mensal_regular | 3685.15 | 200 | 959000.0 |
| renda_extra | 746.04 | 200 | 194344.0 |
| valor_patrimonio_pessoal | 50000.0 | 175 | 6000000.0 |
| meses_no_trabalho | 0.0 | 27 | 32.0 |
| renda_total | 3800.0 | 198 | 959000.0 |
| renda_por_dependente | 3046.06 | 200 | 959000.0 |
| patrimonio_por_renda | 83.267 | 200 | 11029.4118 |
| renda_por_idade | 89.312 | 200 | 31966.6667 |
| idade_clipped | 80.0 | 198 | 90.0 |
| contas_total | 2.0 | 8 | 4.0 |

## Distribuicao do Alvo

| inadimplente | quantidade | percentual |
| --- | --- | --- |
| 0 | 10000 | 50.0 |
| 1 | 10000 | 50.0 |

## Validacoes

| Validacao | Resultado |
| --- | --- |
| Linhas processadas | `20000` |
| Colunas processadas | `1900` |
| Linhas do alvo | `20000` |
| Matriz sem NaN | `True` |
| Formato da matriz | `csr` |
| Densidade da matriz | `0.026968` |
| Features nomeadas | `1900` |
| Nomes de features unicos | `True` |

## Observacao Importante

Esta fase foi criada para testar ganho bruto de performance. Se ela superar a Fase 2.0/2.1, ainda sera necessario investigar quais grupos de features explicam o ganho. Em especial, idade, sexo, nacionalidade, geografia, DDD e localidades devem passar por ablacoe antes de qualquer decisao final.
