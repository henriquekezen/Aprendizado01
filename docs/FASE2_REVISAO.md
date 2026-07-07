# Fase 2.1 - Revisao Etica e Arquitetural do Pre-processamento

## Objetivo

Revisar o pre-processamento da Fase 2 antes da selecao de atributos, incorporando criterios eticos para evitar que variaveis sensiveis ou proxies fortes sejam determinantes na decisao automatizada de credito.

Esta fase foi criada porque a Fase 2 original transformou todas as variaveis disponiveis em features numericas, inclusive variaveis com risco etico, como `sexo`, `nacionalidade`, `estado_onde_nasceu`, localidades granulares e DDDs. Isso e tecnicamente valido para uma competicao, mas exige controle antes de avancar para selecao de atributos e modelagem.

Este documento registra o plano e as decisoes da revisao. A implementacao correspondente foi feita posteriormente em `src/fase2_revisao_preprocessamento.py`, com resultados documentados em `docs/FASE2_REVISAO_IMPLEMENTADA.md`.

## Contexto das Fases Anteriores

A Fase 1 confirmou:

- treino com 20.000 linhas e 42 colunas;
- alvo `inadimplente` balanceado em 50% / 50%;
- `id_solicitante` como identificador;
- `grau_instrucao` e `possui_telefone_celular` constantes;
- presenca de variaveis geograficas e demograficas que podem agir como proxies sensiveis.

A Fase 2 atual gerou:

- pipeline scikit-learn como fonte da verdade;
- one-hot encoding para categoricas;
- imputacao por mediana ou categoria `MISSING`;
- `RobustScaler` para numericas;
- flags de outliers acima do p99;
- matriz final com 20.000 linhas e 1.853 features.

O principal problema da versao atual e que ela ainda permite que features sensiveis ou proxies fortes entrem livremente nos modelos seguintes.

## Decisoes Tomadas

| Tema | Decisao | Justificativa |
| --- | --- | --- |
| `sexo` | Usar apenas para auditoria | E uma variavel sensivel direta e nao deve influenciar decisao de credito. |
| `nacionalidade` | Usar apenas para auditoria | Pode gerar discriminacao direta ou indireta e nao deve entrar no modelo final. |
| `estado_onde_nasceu` | Tratar como variavel sensivel/proxy forte, apenas auditoria | Representa origem geografica da pessoa, nao condicao atual de credito. Pode carregar vies regional. |
| `idade` | Nao usar idade bruta; criar `faixa_etaria` | Idade pode ter relacao plausivel com maturidade financeira, mas valor bruto aumenta risco de uso excessivo. |
| `estado_civil` | Uso normal | Foi considerado aceitavel para este projeto, desde que monitorado nos rankings. |
| `estado_onde_reside` | Substituir por `regiao_reside` por enquanto | Regiao e menos granular que UF/localidade e reduz risco de proxy agressivo. |
| `estado_onde_trabalha` | Tratar como proxy geografico | Pode refletir localidade e condicao socioeconomica; nao entra no conjunto principal por enquanto. |
| `local_onde_reside` e `local_onde_trabalha` | Excluir do modelo compacto/final | Alta cardinalidade: 743 valores cada. Risco alto de overfitting e proxy de microgrupo. |
| DDDs | Excluir do modelo compacto/final | Proxies geograficos granulares com risco etico e de overfitting. |
| Geografia granular | Testar apenas em ablacoe/auditoria | Se trouxer ganho pequeno, deve ser removida; se trouxer ganho alto, investigar possivel desigualdade ou overfitting. |
| Flags de estabilidade | Testar criacao | Variaveis como `mora_onde_nasceu` ou `trabalha_onde_reside` podem representar estabilidade/mobilidade em vez de localidade direta. |

## Decisoes Complementares Sanadas

As duvidas iniciais foram refinadas com as seguintes decisoes:

- `mora_onde_nasceu` sera criada e podera entrar provisoriamente no conjunto balanceado, mas fica marcada como ponto de atencao para refining e ablacoe, pois deriva de `estado_onde_nasceu`;
- `estado_onde_reside` nao entra por enquanto no conjunto principal; a versao inicial usara apenas `regiao_reside`;
- `estado_onde_reside` pode voltar em uma etapa futura se houver evidencia forte de ganho e se passar por teste de ablacoe;
- o criterio exato de "baixa perda de performance" nao sera fixado agora; isso sera decidido mais adiante, durante refining/modelagem, com base nos resultados reais;
- ablacoe e comparacoes de performance ficam planejadas para a Fase 4/refining, enquanto a Fase 3 deve preparar os conjuntos e alertas.

## Faixas Etarias

A idade sera transformada em categorias:

- `<18`
- `18-24`
- `25-34`
- `35-44`
- `45-54`
- `55-64`
- `65+`

Motivos:

- evita uso de idade bruta como escala continua;
- reduz sensibilidade a valores extremos, como idade 7 ou 106;
- permite uma interpretacao mais simples no relatorio;
- preserva parte do sinal plausivel de ciclo de vida financeiro.

## Geografia

Geografia sera tratada em tres niveis:

| Nivel | Variaveis | Uso planejado |
| --- | --- | --- |
| Agregada | `regiao_reside` | Pode entrar no modelo balanceado se trouxer ganho real. |
| Moderada/proxy | `estado_onde_reside`, `estado_onde_trabalha` | Por enquanto, nao entram no conjunto principal; podem ser avaliadas em ablacoe. |
| Granular/proxy forte | DDDs, `local_onde_reside`, `local_onde_trabalha` | Excluir do modelo compacto/final; usar apenas em auditoria ou comparacao. |

Justificativa:

- `local_onde_reside` e `local_onde_trabalha` possuem 743 valores cada;
- muitas localidades tem poucos exemplos, o que aumenta risco de overfitting;
- geografia granular pode funcionar como proxy de classe social, raca, infraestrutura local ou desigualdade historica;
- `regiao_reside` e menos granular e pode capturar diferencas macroeconomicas de forma menos agressiva.

## Novas Features Planejadas

| Feature | Origem | Objetivo |
| --- | --- | --- |
| `faixa_etaria` | `idade` | Usar idade de forma menos granular e mais defensavel. |
| `regiao_reside` | `estado_onde_reside` | Capturar contexto macroregional sem usar localidade granular. |
| `mora_onde_nasceu` | `estado_onde_reside` == `estado_onde_nasceu` | Representar estabilidade/mobilidade sem expor origem diretamente; entra provisoriamente, com asterisco para ablacoe. |
| `trabalha_onde_reside` | `estado_onde_trabalha` == `estado_onde_reside` | Representar proximidade/estabilidade operacional. |

Observacao: `mora_onde_nasceu` precisa ser avaliada com cuidado, pois ainda deriva de `estado_onde_nasceu`. Ela so deve permanecer se for interpretada como estabilidade/mobilidade e nao como origem regional.

## Estrategia Para Garantir Que Variaveis Sensiveis Nao Sejam Determinantes

A garantia mais forte ocorre por remocao, restricao e auditoria por ablacoe.

Regras:

- variaveis sensiveis diretas, como `sexo` e `nacionalidade`, nao entram no conjunto final de treinamento;
- `estado_onde_nasceu` fica na mesma categoria de cuidado de `sexo`: auditoria, nao treino final;
- idade entra apenas como `faixa_etaria`, nao como valor bruto;
- geografia agregada, como `regiao_reside`, pode ser testada no modelo balanceado/final se trouxer ganho real;
- geografia granular, como DDDs, `local_onde_reside` e `local_onde_trabalha`, nao entra no modelo compacto final salvo justificativa muito forte;
- todo uso de geografia sera testado por ablacoe contra uma versao sem variaveis geograficas;
- se variaveis geograficas aparecerem entre as mais importantes, sera feito teste de ablacoe e analise de estabilidade;
- caso a retirada dessas variaveis cause baixa perda de performance, elas serao removidas do modelo final;
- caso a retirada cause alta perda de performance, o ganho sera investigado como possivel proxy de desigualdade ou overfitting antes de qualquer uso definitivo.

## Criterio de Trade-off Etica vs Performance

O criterio inicial sera qualitativo nesta etapa:

- se o modelo balanceado perder pouco em relacao ao modelo completo, o balanceado deve prevalecer;
- se a perda for maior, a decisao nao deve ser automatica: sera necessario analisar quais variaveis explicam a diferenca;
- ganho de performance vindo principalmente de variaveis sensiveis ou proxies fortes nao sera aceito como justificativa suficiente para uso final.

O limite numerico de baixa perda sera definido mais tarde, depois dos primeiros resultados de validacao cruzada. Por enquanto, o importante e manter os conjuntos comparaveis e registrar quais variaveis exigem atencao especial.

## Alteracoes Planejadas no Pipeline da Fase 2

Quando esta revisao for implementada, o pipeline devera:

1. manter `sexo`, `nacionalidade` e `estado_onde_nasceu` fora das features de treino;
2. criar uma area separada de auditoria com essas variaveis, alinhada por `id_solicitante`;
3. substituir `idade` por `faixa_etaria`;
4. criar `regiao_reside`;
5. criar `mora_onde_nasceu` e `trabalha_onde_reside`;
6. remover DDDs e localidades granulares do conjunto compacto/final;
7. manter artefatos separados para comparacao:
   - completo para auditoria;
   - sem sensiveis;
   - sem sensiveis e sem geografia;
   - balanceado com geografia agregada.

## Entregaveis Da Revisao

Implementados:

- script complementar de pre-processamento: `src/fase2_revisao_preprocessamento.py`;
- novo pipeline salvo em `artifacts/fase2_revisao/preprocessador_balanceado.joblib`;
- matriz processada balanceada: `artifacts/fase2_revisao/X_treino_balanceado.npz`;
- tabela de variaveis de auditoria: `artifacts/fase2_revisao/variaveis_auditoria.csv`;
- metadados documentando classificacao etica e asteriscos: `artifacts/fase2_revisao/metadata.json`;
- documentacao de resultado: `docs/FASE2_REVISAO_IMPLEMENTADA.md`.

## Pendencias Para Fases Seguintes

- decidir, em experimento futuro, se `estado_onde_reside` tera um conjunto alem de `regiao_reside`;
- manter o criterio numerico de baixa perda para decisao posterior, durante refining/modelagem;
- fazer a Fase 3 usar `feature_metadata.csv` e `ASTERISCOS_DE_PERFORMANCE.md` para gerar alertas;
- fazer a Fase 4 executar ablacoe com rastreabilidade para geografia, faixa etaria e estabilidade/mobilidade.
