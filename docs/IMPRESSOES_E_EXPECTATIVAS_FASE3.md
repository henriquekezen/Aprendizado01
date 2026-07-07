# Impressoes e Expectativas — Fase 3

> Documento gerado apos a execucao completa da Fase 3 (Analise e Selecao de Atributos).
> Data: 07/07/2026.

---

## 1. Visao Geral dos Resultados

A Fase 3 analisou as **134 features** geradas pela Fase 2 revisada, usando tres metodos complementares:

| Metodo | Finalidade | O que mede |
| --- | --- | --- |
| `mutual_info_classif` | Capturar relacoes nao lineares entre cada feature e o alvo | Quanto de informacao sobre `inadimplente` a feature carrega, sem assumir linearidade |
| `chi2` | Identificar associacoes estatisticas em features categoricas/binarias | Grau de dependencia estatistica entre feature e alvo |
| `ExtraTreesClassifier` (500 arvores) | Importancia baseada em modelo | Quanto cada feature contribui para separar bom pagador de inadimplente em arvores de decisao |

O uso de tres metodos diferentes e proposital: se os metodos concordam, o sinal e forte. Se discordam, ha algo a investigar.

---

## 2. Os Dados Falam: O Que Cada Metodo Revelou

### 2.1. Mutual Information — o metodo que enxerga nao linearidade

O `mutual_info_classif` revelou uma coisa que nenhum dos outros metodos captou com a mesma intensidade:

| Variavel | MI Total | MI Rank | Observacao |
| --- | --- | --- | --- |
| `renda_mensal_regular` | 0.2057 | **1o** | Disparado o atributo com mais informacao mutua |
| `renda_extra` | 0.0195 | **2o** | Segundo, mas ja 10x menor que renda regular |
| `faixa_etaria` | 0.0100 | 3o | — |
| `valor_patrimonio_pessoal` | 0.0078 | 4o | — |
| `possui_telefone_residencial` | 0.0066 | 5o | — |

**Impressao**: a renda mensal regular e, de longe, a variavel com maior conteudo informacional para prever inadimplencia quando analisada isoladamente. Isso e intuitivo: quem ganha mais tem mais margem para pagar. Mas ha uma ressalva importante — os metodos baseados em arvore nao a colocam no topo. Isso sugere que a **renda interage com outras variaveis** e nao atua sozinha como separador limpo entre classes.

### 2.2. Chi-quadrado — o metodo que detecta associacao estatistica

O chi2 funcionou melhor para features categoricas (one-hot) e revelou:

| Variavel | Chi2 Total | Chi2 Rank | Observacao |
| --- | --- | --- | --- |
| `faixa_etaria` | 340.6 | **1o** | Todas as faixas tem chi2 alto, especialmente 55-64 (123.4) |
| `dia_vencimento` | 162.8 | 2o | Dias 25 e 10 tem associacao forte com inadimplencia |
| `possui_telefone_residencial` | 130.7 | 3o | Ter telefone fixo e um sinal forte |
| `estado_civil` | 117.2 | 4o | Estado civil 1 (casado?) com chi2 = 56.9 |
| `ocupacao` | 106.4 | 5o | Ocupacao 1.0 com chi2 = 84.0 |

**Impressao**: o chi2 confirma que `faixa_etaria` tem uma associacao estatistica muito forte com o alvo. Isso levanta a questao: o sinal e de **maturidade financeira real** ou de **discriminacao etaria**? A faixa 55-64 tendo o chi2 mais alto sugere que pessoas mais velhas tem perfil significativamente diferente de pagamento. Isso precisa ser investigado na ablacao.

O `dia_vencimento` em 2o lugar e interessante e talvez contraintuitivo. Veremos adiante.

### 2.3. ExtraTrees — o metodo que usa o modelo

O ranking por importancia de arvores mostra a foto mais proxima do que um modelo de fato usaria:

| Variavel | Tree Importance | Tree Rank | Features | Grupo Etico |
| --- | --- | --- | --- | --- |
| `faixa_etaria` | 0.1317 | **1o** | 7 | idade_controlada ⚠️ |
| `dia_vencimento` | 0.0857 | **2o** | 6 | operacional |
| `regiao_reside` | 0.0787 | **3o** | 5 | geografia_agregada ⚠️ |
| `ocupacao` | 0.0765 | **4o** | 7 | socioeconomica |
| `possui_telefone_residencial` | 0.0617 | **5o** | 2 | operacional |
| `estado_civil` | 0.0579 | **6o** | 8 | perfil_residencial_familiar |
| `profissao` | 0.0525 | **7o** | 19 | socioeconomica |
| `meses_na_residencia` | 0.0440 | **8o** | 3 | perfil_residencial_familiar |
| `qtde_dependentes` | 0.0362 | **10o** | 3 | perfil_residencial_familiar |
| `tipo_residencia` | 0.0364 | **9o** | 7 | perfil_residencial_familiar |
| `renda_mensal_regular` | 0.0314 | **11o** | 3 | socioeconomica |
| `mora_onde_nasceu` | 0.0307 | **12o** | 2 | estabilidade_mobilidade ⚠️ |

**Impressao**: ha uma divergencia reveladora entre os metodos. A renda que era #1 no MI caiu para #11 nas arvores, enquanto `regiao_reside` (que era quase irrelevante no MI — rank #10 com MI = 0.0016) subiu para #3 nas arvores. Isso provavelmente acontece porque:

1. A renda tem alta informacao quando vista sozinha, mas quando combinada com outras variaveis (profissao, patrimonio, cartoes), as arvores preferem splittar por essas proxies mais "limpas".
2. `regiao_reside` funciona como um separador indireto forte — nao tem muita MI individualmente, mas as arvores encontram splits regionais que separam bem as classes. Isso e exatamente o risco de **proxy geografico** que documentamos.

---

## 3. O Mapa de Importancia por Grupo Etico

Esta e uma das analises mais importantes da Fase 3:

| Grupo Etico | % Importancia (Arvores) | % Importancia (MI) | Features | Asterisco |
| --- | --- | --- | --- | --- |
| **Socioeconomica** | 28.2% | 86.2% | 66 | Nao |
| **Operacional** | 28.0% | 4.8% | 30 | Nao |
| **Perfil residencial/familiar** | 17.4% | 4.5% | 21 | Nao |
| **Idade controlada** ⚠️ | 13.2% | 3.6% | 7 | **Sim** |
| **Geografia agregada** ⚠️ | 7.9% | 0.6% | 5 | **Sim** |
| **Estabilidade/mobilidade** ⚠️ | 5.4% | 0.4% | 5 | **Sim** |

### Leitura critica

**O cenario e favoravel, mas nao isento de cuidados.**

- Os tres grupos sem asterisco (socioeconomica + operacional + perfil residencial) somam **73.6%** da importancia por arvores. Isso e bom: significa que a maior parte da capacidade preditiva vem de variaveis defensaveis.

- Os tres grupos com asterisco somam **26.4%**. Isso nao e desprezivel. Se a ablacao mostrar que remover esses 26.4% causa queda grande de performance, teremos um dilema.

- O `mutual_info` conta outra historia: as variaveis socioeconomicas concentram **86.2%** da informacao mutua, o que sugere que a renda e patrimonio sao os sinais mais puros em termos de conteudo informacional. O modelo de arvores "dilui" essa informacao em splits por categorias que nao tem alta MI individualmente mas funcionam como "atalhos" para o mesmo sinal.

---

## 4. Alertas Gerados

A analise automatica gerou dois alertas:

> **ALERTA 1**: `faixa_etaria` aparece no top 25% (rank medio = 1.7). Requer teste de ablacao na Fase 4.

> **ALERTA 2**: `regiao_reside` aparece no top 25% (rank medio = 6.7). Requer teste de ablacao na Fase 4.

### Analise dos alertas

**Sobre `faixa_etaria`** (rank #1): era previsivel que faixa etaria apareceria forte. Idade e historicamente um dos melhores preditores de comportamento de credito — pessoas mais velhas tendem a ter historico mais longo e comportamento mais previsivel. O ponto critico e: estamos usando *faixas*, nao a idade bruta, o que ja mitiga parte do risco. Se a ablacao mostrar que a queda de performance ao remover faixa etaria e moderada, podemos considerar remover. Se a queda for grande, precisamos decidir se o ganho e de maturidade financeira ou de discriminacao etaria.

**Sobre `regiao_reside`** (rank #3 nas arvores, mas MI muito baixo): este e o alerta mais preocupante. A regiao tem alta importancia de arvores mas informacao mutua quase nula. Isso sugere que as arvores estao usando regiao como **atalho para outro sinal** — possivelmente renda regional, infraestrutura, ou algo mais preocupante. A ablacao com o conjunto `features_sem_sensiveis_sem_geografia` (124 features, removendo as 10 de geografia e estabilidade) sera critica.

**Sobre `mora_onde_nasceu`** (rank #12, nao gerou alerta automatico): esta fora do top 25% (rank medio = 18.7), mas ainda tem importancia relevante (~3.1%). Deriva de `estado_onde_nasceu`, que e uma variavel sensivel. A questao e se ela funciona como indicador de estabilidade/mobilidade (aceitavel) ou como proxy de origem (inaceitavel). Com apenas 2 features (sim/nao), seu peso nao e dominante — mas vale monitorar.

---

## 5. Descobertas Surpreendentes

### 5.1. O `dia_vencimento` e mais importante que esperado

`dia_vencimento` aparece como **#2** nas arvores e **#2** no chi2. Isso e surpreendente porque parece ser uma variavel puramente operacional. Hipoteses:

- Pessoas que escolhem dias de vencimento especificos podem ter perfis financeiros diferentes (ex: dia 25 pode coincidir com pagamento de salario);
- Pode haver um vies de amostra: certos produtos podem estar associados a certos dias;
- Pode ser um sinal real: o dia escolhido reflete algum grau de planejamento financeiro.

Em qualquer caso, o `dia_vencimento` e uma variavel **operacional sem risco etico**, entao mesmo sendo forte, nao e um problema — e uma vantagem.

### 5.2. `profissao_9.0` aparece como feature individual #14 nas arvores, mas com MI e chi2 quase zero

Isso e um sinal classico de que a arvore esta encontrando um split especifico para essa categoria que separa bem as classes, mas que pode nao generalizar. Ou `profissao_9.0` e realmente informativa de uma forma nao linear, ou e um sinal de possivel overfitting em uma categoria especifica. A profissao 9 precisa ser verificada quanto a contagem de amostras.

### 5.3. Renda alta no MI mas baixa nas arvores

Conforme discutido na secao 2, a `renda_mensal_regular` e #1 em MI mas #11 nas arvores. Isso nao significa que renda e inutil — significa que quando o modelo tem acesso a *todas* as features simultaneamente, ele encontra separadores melhores que renda bruta. Variaveis como `possui_telefone_residencial`, `ocupacao` e `estado_civil` podem estar servindo como proxies categorizados da mesma informacao que a renda captura de forma continua. Arvores de decisao naturalmente preferem splits binarios em categorias a splits em variaveis continuas ruidosas.

### 5.4. Cartoes de credito menos importantes: Diners, Amex e outros cartoes

`possui_cartao_diners`, `possui_cartao_amex` e `possui_outros_cartoes` estao nos ultimos lugares do ranking (ranks 30, 32 e 29 respectivamente). Isso faz sentido: sao cartoes raros na amostra (0.16%, 0.21% e 0.22% de presenca). Poucas amostras = pouca capacidade preditiva. Na Fase 4, podemos considerar agrupá-los em uma unica flag "possui cartao premium" para testar se o sinal combinado e mais util.

### 5.5. 44 features raras, mas nenhuma constante

A Fase 3 detectou 44 features com presenca < 1%. A maioria sao categorias raras de `profissao` e `profissao_companheiro` (ex: `profissao_1.0` com apenas 1 exemplo, `profissao_5.0` com 1 exemplo). Estas features nao contribuem significativamente para a previsao e adicionam ruido. Observacoes:

- `profissao_1.0`, `profissao_3.0`, `profissao_5.0`, `profissao_14.0` — todas tem importancia de arvores = 0.0 ou quase zero;
- `meses_no_trabalho` e sua versao log1p tambem sao raras (0.14% nao-zero), pois a grande maioria tem valor 0. Apesar disso, a flag de outlier `meses_no_trabalho_acima_p99` funciona melhor;
- Nenhuma feature e verdadeiramente constante (variancia > 1e-6 para todas), o que e bom.

---

## 6. Analise de Cardinalidade vs Importancia

O grafico de cardinalidade vs importancia revela um padrao importante:

- `faixa_etaria` (7 features) tem importancia *desproporcional* para seu numero de features — e o ponto mais alto do grafico;
- `profissao` (19 features) tem importancia *proporcional* — muitas features, importancia moderada;
- `regiao_reside` (5 features) tambem e desproporcional — alta importancia com poucas features;
- `possui_telefone_residencial` (2 features) e notavel: apenas 2 features com importancia alta.

Isso sugere que as variaveis com asterisco (`faixa_etaria`, `regiao_reside`) nao estao sendo favorecidas por alta cardinalidade — ao contrario, elas sao importantes *apesar* de terem poucas categorias. Isso fortalece a hipotese de que o sinal e real (nao e artefato de cardinalidade), o que torna a discussao etica ainda mais importante.

---

## 7. Conjuntos Candidatos Preparados

| Conjunto | Features | Uso |
| --- | --- | --- |
| `features_balanceadas` | 134 | Candidato principal para a Fase 4 |
| `features_sem_sensiveis` | 134 | Identico ao balanceado (sensiveis ja removidas na F2) |
| `features_sem_sensiveis_sem_geografia` | 124 | Para medir dependencia de geografia |
| `variaveis_auditoria_referencia` | 20.000 linhas | Tabela de auditoria com variaveis sensiveis |

A diferenca entre o balanceado (134) e o sem-geografia (124) e de **10 features**: 5 de `regiao_reside`, 2 de `mora_onde_nasceu` e 3 de `trabalha_onde_reside`. Essas 10 features representam **13.3%** da importancia total de arvores (7.9% + 5.4%). Esse e o "custo potencial" de remover toda a geografia.

---

## 8. Expectativas Para a Fase 4

### 8.1. Estimativa de baseline

Com 134 features, alvo balanceado 50/50, e sinais razoavelmente distribuidos, espero que:

- **Regressao Logistica** alcance **60-68%** de acuracia. E o baseline mais simples e nao captura nao linearidade, mas tem as variaveis socioeconomicas com alto MI a seu favor.
- **Random Forest** alcance **68-75%**. Deve capturar as interacoes entre variaveis que o MI individual nao captura.
- **XGBoost / LightGBM** alcance **72-78%**. Historicamente superior em dados tabulares com muitas features categoricas.
- **Ensemble** alcance **74-79%**. A combinacao deve estabilizar as previsoes.

Estas estimativas sao conservadoras. O alvo e perfeitamente balanceado (50/50), entao acuracia acima de 50% ja e sinal. A questao e quao *acima* conseguimos ir.

### 8.2. O teste de ablacao que definira o caminho

O teste mais critico na Fase 4 sera:

```
features_balanceadas (134) vs features_sem_sensiveis_sem_geografia (124)
```

**Cenario A — perda < 1-2 pontos percentuais**: remover geografia e a decisao correta. O modelo mantem performance e fica mais defensavel. Expectativa: **provavel**, dado que a MI de geografia e muito baixa.

**Cenario B — perda de 2-5 pontos**: zona cinzenta. Precisaremos analisar *por que* a geografia ajuda — se e renda regional capturada por outra via, ou se e desigualdade historica codificada.

**Cenario C — perda > 5 pontos**: improvavel com apenas 10 features removidas, mas se acontecer, indica dependencia forte do modelo em sinais geograficos, o que e um alerta serio.

### 8.3. O que esperar de `faixa_etaria`

A faixa etaria concentra 13.2% da importancia. Se removermos:

- A queda de performance sera provavelmente **2-4 pontos** — relevante, mas nao catastrofica;
- Recomendo testar o modelo *com* e *sem* faixa etaria e documentar a diferenca;
- Se a faixa 55-64 for responsavel pela maior parte do ganho, isso e um sinal de que o modelo esta "premiando" maturidade — aceitavel se for maturidade financeira real, questionavel se for vies etario.

### 8.4. Sugestoes de feature engineering para a Fase 4/5

Com base nos dados da Fase 3, algumas features derivadas que poderiam agregar valor:

| Feature proposta | Origem | Hipotese |
| --- | --- | --- |
| `renda_total` | `renda_mensal_regular` + `renda_extra` | Combinar as duas rendas pode dar sinal mais forte |
| `renda_por_dependente` | `renda_total` / (`qtde_dependentes` + 1) | Capacidade de pagamento por pessoa |
| `possui_cartao_premium` | `diners` OR `amex` | Agregar cartoes raros em unica flag |
| `qtde_total_cartoes` | soma de todas as flags de cartao | Indicador de acesso a credito |
| `tempo_estabilidade` | `meses_na_residencia` + `meses_no_trabalho` | Combinar sinais de estabilidade residencial e profissional |

### 8.5. Modelos a priorizar

Com base na distribuicao de importancia:

1. **XGBoost/LightGBM**: deve ser o foco principal. Muitas features categoricas binarizadas, importancia distribuida entre muitos atributos, alvo balanceado — cenario ideal para gradient boosting.
2. **Random Forest**: segundo candidato natural, robusto contra overfitting.
3. **Regressao Logistica com regularizacao L1**: vale testar como baseline *e* como metodo de selecao de features (L1 zera coeficientes de features inuteis).
4. **Ensemble (voting/stacking)**: para o resultado final do Kaggle.

---

## 9. Riscos Identificados e Mitigacoes

| Risco | Probabilidade | Impacto | Mitigacao |
| --- | --- | --- | --- |
| `regiao_reside` agir como proxy de desigualdade | Media | Alto | Ablacao obrigatoria; comparar performance com e sem |
| `faixa_etaria` dominar o modelo | Media-Alta | Medio | Ablacao; verificar se o sinal vem de faixas especificas |
| Features raras de profissao causarem overfitting | Baixa | Baixo | Regularizacao + validacao cruzada devem controlar |
| Modelo memorizar categorias especificas | Media | Medio | Usar `min_samples_leaf` adequado; monitorar desvio entre folds |
| Renda bruta ser ruidosa demais | Baixa | Baixo | Versao log1p ja esta no conjunto; arvores lidam bem |
| `mora_onde_nasceu` funcionar como proxy de origem | Baixa-Media | Alto | Monitorar importancia; se aparecer forte, remover |

---

## 10. Resumo das Impressoes

1. **O conjunto de features e viavel e relativamente limpo.** A Fase 2 revisada fez um bom trabalho removendo sensiveis diretas e proxies granulares. Passamos de 1.853 para 134 features sem perder as variaveis mais informativas.

2. **A importancia esta razoavelmente distribuida.** Nenhuma variavel domina sozinha mais de 14% — o modelo nao sera refem de um unico atributo. Isso e bom para estabilidade e generalizacao.

3. **Os alertas sao gerenciaveis.** `faixa_etaria` e `regiao_reside` precisam de ablacao, mas mesmo que sejam removidas, ~73.6% da importancia vem de variaveis sem asterisco.

4. **A divergencia MI vs arvores e informativa.** Renda e o melhor preditor individual, mas as arvores preferem categorias. Isso sugere que o modelo final se beneficiara de *ambos* os tipos de features.

5. **O `dia_vencimento` e uma surpresa positiva.** Alta importancia sem risco etico — excelente.

6. **O maior risco e a geografia** — nao pelo que ela captura, mas pelo que pode esconder. A ablacao na Fase 4 sera a decisao mais importante do projeto.

---

## 11. Checklist Para Iniciar a Fase 4

- [ ] Usar `features_balanceadas` (134 features) como conjunto principal
- [ ] Treinar baseline com Regressao Logistica (referencia minima)
- [ ] Treinar Random Forest, XGBoost e LightGBM
- [ ] Validacao cruzada 5-fold em todos os modelos
- [ ] Ablacao: modelo com vs sem geografia (134 vs 124 features)
- [ ] Ablacao: modelo com vs sem `faixa_etaria`
- [ ] Usar `variaveis_auditoria_referencia` para cruzar erros com grupos sensiveis
- [ ] Registrar importancia de features em cada modelo treinado
- [ ] Definir criterio numerico de "baixa perda de performance" com resultados reais
- [ ] Considerar feature engineering adicional (renda_total, renda_por_dependente, etc.)
