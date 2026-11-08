# Um milhão de campeonatos imaginários: o que um modelo de gols diz sobre o Brasileirão 2026

*Como simulei os 41 jogos que faltam, onde errei no caminho e por que a resposta honesta é uma faixa de probabilidades, não um número*

Em 7 de novembro de 2026, faltavam 41 jogos do Brasileirão Série A: as rodadas 35 a 38 e um jogo atrasado. Eu queria responder a duas perguntas simples. Qual a chance de cada time ser campeão? E qual a chance de cair? Aqui, "cair" significa terminar entre os quatro últimos, do 17º ao 20º lugar. Chamo essa faixa de Z4.

Não existe bola de cristal. Existe um modelo matemático, com acertos, erros e muitas dúvidas. Este texto conta como ele funciona, o que disse, onde eu errei e por que desconfio até de números que parecem precisos.

## Como o modelo pensa: gols são contagens raras

Pense em quantos carros passam por uma esquina em um minuto. A média é conhecida, mas em cada minuto o número muda. Gols são parecidos: são raros, e cada time tem uma média própria. A matemática que descreve esse tipo de contagem se chama distribuição de Poisson.

Para cada jogo, o modelo estima quantos gols cada time deve marcar:

- **Ataque:** quanto o time marca, comparado à média da liga.
- **Defesa:** quanto o time sofre, comparado à mesma média.
- **Gols esperados** = ataque do time × defesa do adversário × média da liga para aquele mando.

A média da liga é de 1,509 gol para o mandante e 1,076 para o visitante. Ou seja, jogar em casa vale cerca de 40% mais gols.

Para calcular ataque e defesa, uso a temporada atual (peso 1) e as três anteriores (pesos 0,5; 0,25 e 0,125). Quanto mais antiga a temporada, menos ela pesa.

Há ainda um "encolhimento". Cada time recebe 10 jogos fictícios com desempenho médio, o que puxa para o meio quem tem pouco histórico. É o caso de Remo e Chapecoense, promovidos que não estavam na Série A nas temporadas anteriores e têm só os 34 jogos de 2026 como base.

Por fim, trato os gols dos dois times como independentes. Testei essa escolha, e explico o resultado mais adiante.

### Um exemplo: Grêmio x Bahia

Com essas contas, o modelo espera 1,41 gol do Grêmio e 1,20 do Bahia. A partir daí, calcula as probabilidades:

| Resultado | Probabilidade |
|---|---|
| Vitória do Grêmio | 41,8% |
| Empate | 26,2% |
| Vitória do Bahia | 32,0% |

Repare que o placar mais provável, 1 x 1, tem só cerca de 12,4%. Futebol tem muitos placares possíveis, e nenhum deles domina.

### Jogar o campeonato um milhão de vezes

Para cada um dos 41 jogos, o computador sorteia um placar de acordo com essas probabilidades. Depois soma os pontos, ordena a tabela (pontos, vitórias, saldo de gols e gols pró) e repete tudo **um milhão de vezes**. A probabilidade de um time ser campeão é quantas vezes ele foi campeão dividido por um milhão.

É como jogar um dado viciado: você não sabe o que vai sair em cada jogada, mas conhece a proporção de cada face.

## O resultado do modelo principal

| Time | Título | Z4 |
|---|---|---|
| Flamengo | 84,5% | 0% |
| Palmeiras | 15,5% | 0% |
| Grêmio | 0% | 55,2% |
| Corinthians | 0% | 46,0% |
| Vitória | 0% | 42,3% |
| Internacional | 0% | 34,5% |
| Mirassol | 0% | 13,0% |
| Coritiba | 0% | 5,7% |

Remo e Chapecoense aparecem com 100% de chance de rebaixamento.

Só que essa tabela é um único cenário, calculado como se eu conhecesse exatamente a força de cada time. Não conheço.

### Quanto esses números podem variar?

Para medir a incerteza, usei uma técnica chamada bootstrap. Em termos simples: refiz a estimativa 300 vezes, cada vez sorteando de novo os jogos usados para medir as forças, como se a história do campeonato pudesse ter saído um pouco diferente. Os intervalos de 95% mostram a faixa em que a estimativa ficou na maior parte dessas versões.

| Time | Estimativa | Intervalo de 95% |
|---|---|---|
| Flamengo (título) | 84,5% | 74,3% a 90,6% |
| Grêmio (Z4) | 55,2% | 41,8% a 65,1% |
| Corinthians (Z4) | 46,0% | 33,6% a 59,2% |
| Vitória (Z4) | 42,3% | 28,6% a 58,0% |
| Internacional (Z4) | 34,5% | 23,3% a 47,5% |
| Mirassol (Z4) | 13,0% | 6,8% a 20,7% |

Os intervalos são largos. Só o Mirassol fica claramente abaixo dos outros quatro. Entre Grêmio, Corinthians e Vitória, a ordem não é firme.

Há uma armadilha aqui: olhar se os intervalos se sobrepõem não basta. As estimativas dos times se mexem juntas, porque, numa mesma versão do sorteio, quando um sobe o outro tende a descer. Por isso comparei a diferença dentro de cada versão. Abaixo, "p.p." são pontos percentuais.

| Comparação (diferença de Z4) | Diferença | Intervalo de 95% |
|---|---|---|
| Grêmio − Internacional | +20,7 p.p. | +0,9 a +35,3 |
| Grêmio − Mirassol | +42,3 p.p. | +22,6 a +55,9 |
| Corinthians − Mirassol | +33,0 p.p. | +18,8 a +46,5 |
| Corinthians − Vitória | +3,7 p.p. | −17,0 a +24,7 |

A diferença entre Grêmio e Internacional quase não exclui o zero. A diferença entre Corinthians e Vitória inclui o zero com folga.

### Outros modelos, outras faixas

Também montei três modelos alternativos que usam as odds de fechamento das casas de apostas, uma forma de resumir o que o mercado pensava antes de cada jogo. Eles dão outros valores de Z4:

| Time | Faixa entre os modelos alternativos |
|---|---|
| Grêmio | 60,0% a 63,9% |
| Corinthians | 31,8% a 38,7% |
| Vitória | 47,4% a 48,9% |
| Internacional | 28,6% a 32,6% |
| Mirassol | 13,3% a 15,4% |

A mensagem é a mesma em todos os casos: apresentar faixas, não um número só.

## Os erros que mudaram os números

Nenhum modelo nasce pronto. Três erros meus alteraram os resultados:

- **Um jogo que já tinha acontecido.** O banco de dados principal ainda não tinha Vitória 0 x 3 Fluminense, jogo de 6 de novembro. O modelo simulava uma partida que já estava decidida. Ao incluir o resultado, obtido no ESPN, o Z4 do Vitória subiu de 29,6% para cerca de 44%.
- **Um parâmetro que aprendeu demais.** O ρ (rô) mede a dependência entre os placares baixos (0x0, 0x1, 1x0, 1x1). Estimado nos próprios jogos de 2026, deu −0,10, e isso fazia o modelo prever empates demais: 28,7% previstos contra 26,5% reais. Fora da amostra, o valor ótimo ficou perto de zero. Usar zero melhorou a previsão em 11 de 14 temporadas.
- **Uma frase errada no README.** Eu tinha escrito que intervalos que se sobrepõem significam times indistinguíveis. Isso não é verdade, como mostra a tabela de diferenças acima. O certo é comparar a diferença par a par dentro do bootstrap.

## Como testei se o modelo era bom

Um bom modelo não é o que parece mais sofisticado. É o que prevê melhor jogos que ainda não viu. Para isso fiz backtests "walk-forward": cada jogo passado foi previsto usando apenas dados anteriores a ele, como se eu estivesse na véspera da partida.

**O que funcionou:**

- **Temporadas anteriores com peso decrescente.** Melhorou a previsão em todas as temporadas testadas (+0,039 no log-placar com duas temporadas anteriores). O log-placar mede o quanto o modelo deu probabilidade ao placar que de fato aconteceu. Quanto maior, melhor.
- **Encolhimento de 10 jogos fictícios.** +0,0064 ± 0,0017 no log-placar, em 10 de 11 temporadas. Nos jogos que envolvem um promovido, o ganho foi maior (+0,0172).
- **ρ = 0.** Melhorou o log-placar em 11 de 14 temporadas.

**O que não funcionou:**

- **Dar mais peso a jogos recentes.** Quanto mais forte o peso, pior a previsão.
- **Forma recente (últimos 8 a 20 jogos).** Janelas curtas pioram; com 20 jogos, empata. Amostra curta é barulhenta.
- **Ajuste completo por máxima verossimilhança.** Ficou ligeiramente pior que o atalho usado.
- **Jogos de outras competições** (descanso, cansaço, time "ativo" ou "eliminado"). Nenhum efeito significativo, e todos pioraram o backtest.
- **"Moral do time"** (resultado do último jogo, sequências de empates). Sem ganho. A ideia de que um time que empata muito "está devendo uma vitória" não se sustentou: é a falácia do apostador, que acredita que o acaso tem memória.
- **Mando de campo próprio de cada time.** Sem ganho; com poucos jogos por time, é difícil separar esse efeito do acaso.
- **Nível do mando calculado só com a temporada atual.** Pior que usar as temporadas ponderadas, pelo mesmo motivo: poucos jogos.
- **Normalizar cada temporada pela sua média de gols.** +0,0003, sem ganho relevante.
- **Ajustar pela força dos adversários já enfrentados.** Não acrescentou nada além do encolhimento.
- **Prior especial para promovidos** (usando o desempenho de promovidos anteriores). Não ajudou.
- **Fator de empate.** Não acrescentou nada.

**Duas pistas com ganho pequeno, que não adotei:**

- **Escalação real do jogo** (um teste de "oráculo", que usa a escalação que de fato jogou). Melhorou o acerto de vitória, empate e derrota em +0,0090 ± 0,0033, mas só em 4 temporadas e de forma instável. Na prática, a escalação não se conhece antes do jogo.
- **Mistura de 25% de "xG de chutes"** (gols esperados calculados a partir dos chutes, com dados do ESPN disponíveis em apenas 74% dos jogos). Melhorou o placar em +0,0028 ± 0,0012, mas não melhorou o acerto de vitória, empate e derrota.

Ganhos pequenos e instáveis não justificam mudar o modelo. Os próprios testes também têm ressalvas: agrupando os jogos por temporada, a incerteza sobe cerca de 1,4 vez, e a escolha entre 2 e 5 temporadas anteriores está dentro do ruído.

## Comparação com a realidade e com o mercado

Nos 339 jogos de 2026 já disputados, previstos sem ver o resultado:

- O modelo acerta o resultado mais provável (vitória do mandante, empate ou vitória do visitante) em cerca de 52% dos jogos. Apostar sempre no mandante acertaria 49%.
- Acerta o placar exato em 13,6% dos jogos. O modelo esperava acertar 12,5%, então as probabilidades de placar estão bem calibradas.

Em 3.860 jogos de 2013 a 2026, a comparação ficou assim:

| Forma de prever | Acerto do resultado mais provável |
|---|---|
| Sempre o mandante | 48,4% |
| Modelo | 50,3% |
| Mercado de apostas | 52,1% |

Ou seja, mesmo o mercado, com toda a informação disponível, acerta pouco mais da metade. Futebol tem muito acaso. O empate quase nunca é o resultado mais provável (menos de 1% dos jogos), então acertar vitória, empate ou derrota é uma métrica ruim para avaliar um modelo.
O modelo fica cerca de 1,8 ponto percentual abaixo do mercado. A diferença vem de informação que um modelo só de gols não tem: escalação, lesões, motivação.

## Mais simulações dão precisão, não acerto

Imagine uma moeda viciada, com 60% de cara. Se você jogá-la 10 vezes, o resultado é muito barulhento. Se jogar 1 milhão de vezes, descobre com precisão que sai perto de 60%. Mas, se você partir do pressuposto de que a moeda é honesta, jogar 1 milhão de vezes só lhe dará, com muita precisão, a resposta errada: 50%.

Mais jogadas reduzem o erro do sorteio. Não corrigem a premissa.

Medi isso com sete tamanhos de simulação, de 200 mil a 2,5 milhões, e dez sementes (sequências de sorteio) para cada um. O erro médio do Z4 caiu de cerca de 0,075 ponto percentual para 0,017, exatamente como a teoria prevê. Mas o acerto contra os jogos reais de 2026 não mudou: ficou em 51,9% em todos os casos.

O erro que importa é outro. A largura dos intervalos do bootstrap, entre 14 e 29 pontos percentuais, é centenas de vezes maior que o erro do sorteio. Rodar mais simulações não torna o número mais confiável; o que limita a confiança é a quantidade de jogos para estimar a força dos times.

## Limites, com franqueza

- **O acerto do Z4 de 2026 só poderá ser conferido quando o campeonato acabar.** Até lá, é previsão.
- **O modelo trata a força de cada time como constante durante a temporada.** Isso não é verdade. O Corinthians caiu de 1,91 ponto por jogo (de abril a agosto) para 0,42 (de agosto a novembro). Nos jogos de 2026 já disputados, fez 37 pontos contra 44,7 que o modelo esperava. Se parte dessa queda é real, o risco de rebaixamento dele está subestimado.
- **O modelo é só de gols.** Não considera lesões, escalação do dia ou troca de técnico.
- **Parte dos dados vem de fontes não oficiais.** ESPN e Cartola são interfaces não oficiais e podem mudar sem aviso.
- **Não usei as notas de jogadores do SofaScore.** Não há API pública, e o site bloqueia robôs.
- **O bootstrap é um piso, não o teto da incerteza.** Ele não captura a mudança de elenco entre temporadas, a escolha dos parâmetros nem as lesões. A incerteza real é maior que a mostrada.

## Como reproduzir

O código é em Python, com as bibliotecas numpy e pandas. Os dados vêm do football-data e do ESPN. Os arquivos principais do projeto são:

- `simulacao_final.py`: o modelo principal.
- `gerar_tudo.py`: roda a rodada completa, com os gráficos.
- `grafico_verificacao.py`: página que compara o modelo com os jogos de 2026 já disputados.
- `experimentos/`: pasta com um script por ideia testada, inclusive as que não funcionaram.

## A lição principal

Com poucos jogos e muito acaso, o valor está em duas coisas: quantificar a incerteza e testar cada ideia contra dados, inclusive as que parecem óbvias. "Moral do time" e "time devendo vitória" soam bem, e não sobreviveram ao teste.

*Aviso: este texto descreve um exercício de modelagem estatística sobre um campeonato em andamento. Não é recomendação de aposta. Probabilidades de modelo não garantem nenhum resultado, e apostar envolve risco real de perder dinheiro.*

https://statsultra.com/dixon-coles-model/
https://www.sportmonks.com/glossary/monte-carlo-simulation/
https://www.sportmonks.com/glossary/brier-score/
https://sol.sbc.org.br/index.php/sbgames_estendido/article/view/45918/45679
file:///C:/Users/Victor%20Leal/Downloads/45918-1514-38289-1-10-20261006.pdf
https://medium.com/@markfootballdata/thats-not-how-it-should-have-ended-a30a9ff0a049