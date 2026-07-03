# Fase 1 - Exploracao Inicial dos Dados

## Objetivo

Conhecer a estrutura e a qualidade inicial dos dados antes de qualquer etapa de pre-processamento ou modelagem. Esta fase nao altera a base, nao remove colunas e nao usa o conjunto de teste da competicao.

## Execucao

Script executado:

```bash
python src/fase1_exploracao.py
```

Arquivos lidos:

- `data/conjunto_de_treinamento.csv`
- `data/dicionario_de_dados.xlsx`, aba `Conjunto de Treinamento`
- `data/exemplo_arquivo_respostas.csv`, apenas para validar o formato de submissao

## Validacoes Estruturais

- Shape do treinamento: `20000` linhas x `42` colunas.
- Shape do exemplo de respostas: `5000` linhas x `2` colunas.
- Coluna alvo `inadimplente` presente: `True`.
- Coluna de identificacao `id_solicitante` presente: `True`.
- IDs duplicados: `0`.
- Ordem e nomes das colunas batem com o dicionario: `True`.
- Colunas apenas no CSV de treino: `[]`.
- Colunas apenas no dicionario: `[]`.
- Colunas do exemplo de respostas: `['id_solicitante', 'inadimplente']`.

O treino possui 41 atributos mais a variavel alvo `inadimplente`.

## Distribuicao da Variavel Alvo

| inadimplente | quantidade | percentual |
| --- | --- | --- |
| 0 | 10000 | 50.0 |
| 1 | 10000 | 50.0 |

A base esta perfeitamente balanceada entre bons pagadores e inadimplentes. Um classificador ingenuo que sempre previsse a classe majoritaria teria acuracia de `50.00%`, pois nao ha classe majoritaria.

## Valores Faltantes

| variavel | faltantes | faltantes_pct | tipo_sugerido |
| --- | --- | --- | --- |
| grau_instrucao_companheiro | 12860 | 64.3 | categorica_codificada |
| profissao_companheiro | 11514 | 57.57 | categorica_codificada |
| profissao | 3097 | 15.48 | categorica_codificada |
| ocupacao | 2978 | 14.89 | categorica_codificada |
| meses_na_residencia | 1450 | 7.25 | numerica_quantitativa |
| tipo_residencia | 536 | 2.68 | categorica_codificada |

As colunas com maior concentracao de faltantes estao ligadas ao companheiro do solicitante. Isso provavelmente indica ausencia de companheiro ou informacao nao fornecida, mas a decisao de tratamento fica para a Fase 2.

## Variaveis Constantes

| variavel | valores_unicos | tipo_sugerido |
| --- | --- | --- |
| grau_instrucao | 1 | categorica_codificada |
| possui_telefone_celular | 1 | categorica_nominal_binaria |

Variaveis constantes nao carregam informacao discriminativa no conjunto de treinamento. Elas devem ser consideradas na Fase 2 ou Fase 3, mas ainda nao foram removidas nesta fase.

## Tipos de Variaveis

| papel | tipo_sugerido | quantidade |
| --- | --- | --- |
| alvo | binaria | 1 |
| atributo | categorica_codificada | 15 |
| atributo | categorica_nominal_binaria | 16 |
| atributo | numerica_quantitativa | 9 |
| identificador | nao_preditiva | 1 |

A classificacao acima combina o dicionario de dados com o significado das colunas. Algumas variaveis sao numericas no arquivo, mas representam codigos ou categorias, como DDD, profissao, ocupacao, produto solicitado, estado civil e localidade.

## Estatisticas Numericas

| variavel | count | mean | std | min | mediana | max |
| --- | --- | --- | --- | --- | --- | --- |
| qtde_dependentes | 20000.0 | 0.67 | 1.24 | 0.0 | 0.0 | 53.0 |
| idade | 20000.0 | 42.35 | 14.93 | 7.0 | 40.0 | 106.0 |
| meses_na_residencia | 18550.0 | 9.57 | 10.65 | 0.0 | 6.0 | 228.0 |
| qtde_contas_bancarias_especiais | 20000.0 | 0.36 | 0.48 | 0.0 | 0.0 | 2.0 |
| renda_mensal_regular | 20000.0 | 957.13 | 11353.97 | 69.0 | 500.0 | 959000.0 |
| meses_no_trabalho | 20000.0 | 0.01 | 0.39 | 0.0 | 0.0 | 32.0 |
| renda_extra | 20000.0 | 39.1 | 1387.43 | 0.0 | 0.0 | 194344.0 |
| qtde_contas_bancarias | 20000.0 | 0.36 | 0.48 | 0.0 | 0.0 | 2.0 |
| valor_patrimonio_pessoal | 20000.0 | 2095.61 | 44033.44 | 0.0 | 0.0 | 6000000.0 |

Rendas e patrimonio apresentam valores extremos, entao os graficos usam visualizacao limitada ao percentil 99 apenas para facilitar leitura. Nenhum outlier foi removido ou tratado nesta fase.

## Graficos Gerados

- `graficos/fase1/distribuicao_alvo.png`
- `graficos/fase1/valores_faltantes.png`
- `graficos/fase1/histogramas_numericos.png`
- `graficos/fase1/contagens_categoricas.png`
- `graficos/fase1/boxplots_financeiros.png`

## Achados Principais

- O arquivo de treinamento foi carregado corretamente com separador `,`.
- O conjunto tem 20.000 registros, 41 atributos e 1 alvo.
- A variavel alvo esta balanceada: 10.000 registros de cada classe.
- Existem 6 colunas com valores faltantes.
- `grau_instrucao` e `possui_telefone_celular` aparecem constantes no treino.
- `id_solicitante` e apenas identificador e nao deve ser usado como atributo preditivo.
- Ha varias colunas numericas que devem ser tratadas como categoricas codificadas.

## Encaminhamentos Para as Proximas Fases

- Fase 2 deve decidir como imputar valores faltantes, especialmente nas variaveis de companheiro, profissao, ocupacao e residencia.
- Fase 2 deve separar variaveis quantitativas de codigos categoricos antes de codificar e normalizar.
- Fase 3 deve avaliar se variaveis constantes, quase constantes ou muito granulares devem ser removidas.
- Fase 3 deve investigar relacoes entre renda, idade, tempo de residencia, emprego e inadimplencia.
