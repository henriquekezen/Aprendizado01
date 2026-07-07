# Fase 2.1 - Revisao Implementada do Pre-processamento

## Objetivo

Implementar uma versao balanceada do pre-processamento, mantendo variaveis sensiveis e proxies fortes fora da matriz de treino e salvando essas informacoes em tabela separada para auditoria.

## Decisoes Aplicadas

- `sexo`, `nacionalidade` e `estado_onde_nasceu` nao entram no modelo; ficam apenas em `variaveis_auditoria.csv`.
- `idade` bruta nao entra no modelo; foi substituida por `faixa_etaria`.
- A unica geografia direta inicial no conjunto balanceado e `regiao_reside`.
- `estado_onde_reside`, `estado_onde_trabalha`, DDDs e `local_onde_*` ficam fora da matriz de treino.
- `mora_onde_nasceu` e `trabalha_onde_reside` entram provisoriamente como features de estabilidade/mobilidade, marcadas com asterisco de performance.
- O criterio numerico de baixa perda de performance continua reservado para refining/modelagem.

## Artefatos Gerados

- `artifacts/fase2_revisao/preprocessador_balanceado.joblib`
- `artifacts/fase2_revisao/X_treino_balanceado.npz`
- `artifacts/fase2_revisao/y_treino.csv`
- `artifacts/fase2_revisao/features_balanceadas.csv`
- `artifacts/fase2_revisao/feature_metadata.csv`
- `artifacts/fase2_revisao/variaveis_auditoria.csv`
- `artifacts/fase2_revisao/metadata.json`

## Politica de Auditoria

| variavel | classificacao | uso |
| --- | --- | --- |
| sexo | sensivel_direta | auditoria_apenas |
| nacionalidade | sensivel_direta | auditoria_apenas |
| estado_onde_nasceu | sensivel_direta | auditoria_apenas |
| idade | proxy_ou_bruta_removida | auditoria_apenas_ou_derivacao_controlada |
| estado_onde_reside | proxy_ou_bruta_removida | auditoria_apenas_ou_derivacao_controlada |
| estado_onde_trabalha | proxy_ou_bruta_removida | auditoria_apenas_ou_derivacao_controlada |
| codigo_area_telefone_residencial | proxy_ou_bruta_removida | auditoria_apenas_ou_derivacao_controlada |
| codigo_area_telefone_trabalho | proxy_ou_bruta_removida | auditoria_apenas_ou_derivacao_controlada |
| local_onde_reside | proxy_ou_bruta_removida | auditoria_apenas_ou_derivacao_controlada |
| local_onde_trabalha | proxy_ou_bruta_removida | auditoria_apenas_ou_derivacao_controlada |
| faixa_etaria | feature_derivada_com_asterisco | entra_balanceado_monitorada |
| mora_onde_nasceu | feature_derivada_com_asterisco | entra_balanceado_monitorada |
| regiao_reside | feature_derivada_com_asterisco | entra_balanceado_monitorada |
| trabalha_onde_reside | feature_derivada_com_asterisco | entra_balanceado_monitorada |

## Resumo Por Grupo Etico

| grupo_etico | uso_recomendado | features_processadas |
| --- | --- | --- |
| estabilidade_mobilidade | balanceado_com_asterisco | 5 |
| geografia_agregada | balanceado_com_asterisco | 5 |
| idade_controlada | balanceado_com_asterisco | 7 |
| operacional | balanceado | 30 |
| perfil_residencial_familiar | balanceado | 21 |
| socioeconomica | balanceado | 66 |

## Features Com Asterisco

| variavel_original | features_processadas |
| --- | --- |
| faixa_etaria | 7 |
| mora_onde_nasceu | 2 |
| regiao_reside | 5 |
| trabalha_onde_reside | 3 |

## Distribuicao do Alvo

| inadimplente | quantidade | percentual |
| --- | --- | --- |
| 0 | 10000 | 50.0 |
| 1 | 10000 | 50.0 |

## Validacoes

| Validacao | Resultado |
| --- | --- |
| Linhas processadas | `20000` |
| Colunas processadas | `134` |
| Linhas do alvo | `20000` |
| Matriz sem NaN | `True` |
| Formato da matriz | `csr` |
| Densidade da matriz | `0.219093` |
| Features nomeadas | `134` |
| Nomes de features unicos | `True` |
| Variaveis proibidas na matriz | `[]` |
| Sem variaveis proibidas na matriz | `True` |

## Faixas Etarias

Faixas usadas:

<18, 18-24, 25-34, 35-44, 45-54, 55-64, 65+

## Encaminhamento

A Fase 3 deve usar `feature_metadata.csv` para agrupar importancia por variavel original e por grupo etico. As features com `asterisco_performance = True` devem aparecer explicitamente nos relatorios e ser avaliadas em ablacoe/refining.
