# Fase 2 - Pre-processamento dos Dados

## Objetivo

Transformar a base bruta em uma matriz numerica pronta para modelagem, sem tocar no conjunto de teste da competicao e evitando vazamento de dados. A fonte da verdade desta fase e um `Pipeline` do scikit-learn salvo em disco.

## Decisoes Arquiteturais

| Decisao | Escolha | Pros | Contras |
| --- | --- | --- | --- |
| Fonte da verdade | `Pipeline` + `ColumnTransformer` | Reprodutivel, reduz vazamento, reaplicavel na Fase 5 | Menos inspecionavel que um CSV manual |
| Codificacao categorica | One-hot com `handle_unknown="ignore"` | Evita ordem falsa e aceita categorias novas | Aumenta dimensionalidade |
| Faltantes numericos | Mediana | Robusta contra outliers | Nao modela relacao entre variaveis |
| Faltantes categoricos | Categoria `MISSING` | Preserva sinal de ausencia | Pode criar categorias pouco informativas |
| Escala numerica | `RobustScaler` | Mais estavel com extremos | Mantem extremos, apenas reescala |
| Outliers | Flags acima do p99 + `log1p` | Preserva informacao e reduz assimetria | Cria mais features |
| Persistencia da matriz | `.npz` esparso | Adequado para one-hot de alta cardinalidade | Menos legivel que CSV |

## Entradas e Saidas

Entrada:

- `data/conjunto_de_treinamento.csv`

Saidas:

- `artifacts/fase2/preprocessador.joblib`
- `artifacts/fase2/X_treino_processado.npz`
- `artifacts/fase2/y_treino.csv`
- `artifacts/fase2/features_processadas.csv`
- `artifacts/fase2/metadata.json`

## Colunas Removidas dos Atributos

| coluna |
| --- |
| id_solicitante |
| grau_instrucao |
| possui_telefone_celular |

`id_solicitante` e identificador. `grau_instrucao` e `possui_telefone_celular` foram removidas por serem constantes no treinamento, conforme a Fase 1.

## Valores Faltantes Tratados

| variavel | faltantes | faltantes_pct |
| --- | --- | --- |
| grau_instrucao_companheiro | 12860 | 64.3 |
| profissao_companheiro | 11514 | 57.57 |
| profissao | 3097 | 15.48 |
| ocupacao | 2978 | 14.89 |
| meses_na_residencia | 1450 | 7.25 |
| tipo_residencia | 536 | 2.68 |

Numericas foram imputadas com mediana. Categoricas foram imputadas com `MISSING`.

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

As flags indicam valores acima do p99 aprendido no `fit`. Nenhuma linha foi removida.

## Distribuicao do Alvo

| inadimplente | quantidade | percentual |
| --- | --- | --- |
| 0 | 10000 | 50.0 |
| 1 | 10000 | 50.0 |

O alvo foi salvo separadamente e nao entrou nas features.

## Resumo das Features

| grupo | quantidade |
| --- | --- |
| numericas_base | 9 |
| categoricas_one_hot | 29 |
| features_log1p | 6 |
| flags_acima_p99 | 7 |
| features_processadas_finais | 1853 |

## Validacoes

| Validacao | Resultado |
| --- | --- |
| Linhas processadas | `20000` |
| Colunas processadas | `1853` |
| Linhas do alvo | `20000` |
| Matriz sem NaN | `True` |
| Formato da matriz | `csr` |
| Densidade da matriz | `0.019072` |
| Features nomeadas | `1853` |
| Nomes de features unicos | `True` |

## Encaminhamento

A Fase 3 deve usar o pipeline e a matriz processada para analise de atributos. A Fase 4 deve encaixar este pre-processamento dentro da validacao cruzada, treinando o pipeline apenas nos folds de treino para evitar vazamento.
