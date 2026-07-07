# Asteriscos de Performance e Etica

## Objetivo

Registrar variaveis e grupos de variaveis que nao sao unanimidade para entrar ou sair do modelo.

Estes pontos exigem atencao especial nas etapas de refining, ablacoe e decisao final. A ideia nao e bloquear toda variavel potencialmente util, mas impedir que performance aparente esconda discriminacao, proxy sensivel ou overfitting.

## Como Usar Este Documento

Durante Fase 3, Fase 4 e refining:

- toda variavel marcada aqui deve aparecer nos relatorios de importancia;
- se aparecer entre as mais importantes, deve gerar alerta;
- se sua remocao causar baixa perda de performance, deve ser removida do modelo final;
- se sua remocao causar alta perda, o ganho deve ser investigado antes de qualquer decisao;
- nenhuma variavel sensivel direta pode ser usada como justificativa principal de decisao.

O criterio numerico de baixa perda de performance sera definido mais adiante, quando houver resultados reais de validacao cruzada.

## Asteriscos Principais

| Variavel ou grupo | Status atual | Por que nao e unanimidade | Tratamento planejado |
| --- | --- | --- | --- |
| `sexo` | Fora do treino; auditoria apenas | Variavel sensivel direta. Pode gerar discriminacao direta. | Manter apenas para auditoria de vies. |
| `nacionalidade` | Fora do treino; auditoria apenas | Variavel sensivel/protegida, com risco de discriminacao direta ou indireta. | Manter apenas para auditoria. |
| `estado_onde_nasceu` | Fora do treino; auditoria apenas | Origem geografica da pessoa; pode carregar vies regional e funcionar como proxy sensivel. | Tratar na mesma categoria de cuidado de `sexo`. |
| `idade` bruta | Fora do treino final | Pode ser util, mas como numero bruto pode pesar demais ou criar tratamento injusto. | Substituir por `faixa_etaria`. |
| `faixa_etaria` | Pode entrar no balanceado | E util para maturidade financeira, mas ainda deriva de idade. | Monitorar importancia e testar ablacoe se aparecer forte demais. |
| `mora_onde_nasceu` | Entra provisoriamente | Pode representar estabilidade/mobilidade, mas deriva de `estado_onde_nasceu`. | Manter com asterisco; testar ablacoe e revisar se aparecer muito importante. |
| `trabalha_onde_reside` | Pode entrar provisoriamente | Pode representar estabilidade operacional, mas usa `estado_onde_trabalha`, que e proxy geografico. | Monitorar importancia e testar ablacoe. |
| `regiao_reside` | Pode entrar no balanceado | Geografia agregada pode capturar contexto macroeconomico, mas ainda e proxy geografico. | Usar por enquanto; comparar contra versao sem geografia. |
| `estado_onde_reside` | Fora por enquanto | Menos granular que localidade, mas ainda pode capturar desigualdade regional. | Nao entra agora; pode voltar em experimento futuro se houver justificativa. |
| `estado_onde_trabalha` | Fora do principal; proxy | Pode refletir mercado de trabalho e mobilidade, mas tambem localidade/socioeconomia. | Tratar como proxy; avaliar apenas em experimento/ablacao. |
| DDD residencial/trabalho | Fora do compacto/final | Proxy geografico granular, com risco de capturar localidade e classe social. | Usar apenas para auditoria ou comparacao. |
| `local_onde_reside` | Fora do compacto/final | Alta cardinalidade, 743 valores; risco alto de overfitting e microgrupo. | Usar apenas em baseline/auditoria; remover se ganho for pequeno. |
| `local_onde_trabalha` | Fora do compacto/final | Mesma granularidade de `local_onde_reside`; risco de overfitting. | Usar apenas em baseline/auditoria; remover se ganho for pequeno. |
| variaveis de renda/patrimonio | Entram normalmente | Sao relevantes para credito, mas podem refletir desigualdade socioeconomica. | Usar, mas monitorar outliers e importancia. |
| profissao/ocupacao | Entram normalmente com cuidado | Relevantes para capacidade de pagamento, mas podem carregar vies socioeconomico. | Monitorar importancia e estabilidade. |
| estado civil | Entra normalmente | Foi aceito como variavel normal neste projeto, mas ainda pode ter implicacoes sociais. | Usar normalmente; apenas monitorar ranking. |

## Pontos Que Exigem Ablacao

Os seguintes grupos devem ter comparacao explicita com e sem eles:

1. sensiveis diretas:
   - `sexo`;
   - `nacionalidade`;
   - `estado_onde_nasceu`.

2. idade:
   - sem idade;
   - com `faixa_etaria`;
   - nunca idade bruta no conjunto final.

3. geografia agregada:
   - sem geografia;
   - com `regiao_reside`.

4. geografia moderada:
   - avaliar futuramente `estado_onde_reside` se houver justificativa;
   - `estado_onde_trabalha` apenas como experimento/proxy.

5. geografia granular:
   - DDDs;
   - `local_onde_reside`;
   - `local_onde_trabalha`.

6. estabilidade/mobilidade:
   - `mora_onde_nasceu`;
   - `trabalha_onde_reside`.

## Decisoes Atuais

- `sexo`, `nacionalidade` e `estado_onde_nasceu` ficam apenas para auditoria.
- `idade` sera usada como `faixa_etaria`, nao como numero bruto.
- `regiao_reside` sera a unica geografia direta permitida inicialmente no conjunto balanceado.
- `estado_onde_reside` fica fora por enquanto, mas pode ser reavaliado no futuro.
- DDDs e `local_onde_*` ficam fora do modelo compacto/final.
- `mora_onde_nasceu` entra por enquanto, mas com asterisco forte.
- `trabalha_onde_reside` pode entrar como estabilidade/mobilidade, tambem com asterisco.
- O limite de baixa perda de performance sera decidido mais tarde, com resultados reais.

## Sinais de Alerta no Refining

Durante analise de importancia e ablacoe, estes casos devem acionar revisao humana:

- `mora_onde_nasceu` aparece entre as features mais importantes;
- `regiao_reside` responde por parcela alta da importancia agregada;
- remover geografia derruba muito a acuracia;
- variaveis socioeconomicas extremas dominam a decisao;
- profissao/ocupacao aparecem como principais explicadores sem suporte em outras variaveis;
- modelo completo supera muito o balanceado por causa de variaveis sensiveis/proxy;
- features raras de localidade parecem explicar muitos acertos.

## Principio de Decisao

Performance importa, mas nao e suficiente.

Uma variavel pode permanecer no modelo final quando:

- tem justificativa operacional clara;
- nao e sensivel direta;
- nao domina a decisao sozinha;
- passa por teste de ablacoe;
- melhora performance de forma relevante;
- nao parece capturar apenas desigualdade historica, localidade granular ou grupo protegido.

Uma variavel deve ser removida ou mantida apenas para auditoria quando:

- e sensivel direta;
- e proxy forte sem justificativa operacional;
- gera ganho pequeno de performance;
- cria risco alto de overfitting;
- dificulta defender o modelo no relatorio.

