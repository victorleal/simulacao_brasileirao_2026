# Simulação de Monte Carlo do Brasileirão 2026

Estima a probabilidade de título, G4, G6 e rebaixamento simulando os jogos que faltam
(10 jogos, a última rodada; resultados até 29/11/2026). Dados: [football-data.co.uk](https://www.football-data.co.uk/new/BRA.csv),
baixados automaticamente pelos scripts, **complementados com os jogos já encerrados no ESPN** que o football-data
ainda não trouxe (`complemento_espn.py`; em 07/11/2026 faltava Vitória 0 x 3 Fluminense, de 06/11, e antes dessa
correção o modelo simulava esse jogo como se não tivesse acontecido).

## Instalação

Requer Python 3.10+ e só duas dependências, `numpy` e `pandas` (`requirements.txt`); o resto usa a biblioteca
padrão. Não há Docker de propósito: o projeto é um conjunto de scripts com 2 pacotes, a saída são arquivos
HTML/CSV na própria pasta e não há serviço, banco ou dependência de sistema; um contêiner só acrescentaria
complexidade (e dificultaria abrir os gráficos). Use um ambiente virtual:

```
python -m venv .venv
.venv\Scripts\activate             # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Os scripts baixam os dados sozinhos (football-data.co.uk e ESPN), então é preciso internet na primeira execução;
depois vale o cache de 6 h em `dados/` (ou `--atualizar`). Os gráficos saem em `graficos/*.html`: abra no navegador.

## Quais arquivos rodar

| objetivo | comando |
|---|---|
| **Tudo de uma vez** (o que a maioria quer) | `python gerar_tudo.py` |
| Só as probabilidades do modelo principal (tabela no terminal) | `python simulacao_final.py` |
| Gráficos individuais (precisam de uma rodada já gerada em `dados/`) | `grafico_z4.py <Time>`, `grafico_proximo_jogo.py <Time>`, `grafico_rodadas.py`, `grafico_verificacao.py` |
| Reproduzir os backtests citados abaixo | scripts de `experimentos/` (ver a lista em "Estrutura") |

Os nomes dos times são os do football-data, sem acento (`Gremio`, `Vitoria`, `Corinthians`...). Rode sempre a partir da
pasta do projeto. Os scripts de `versoes_anteriores/` e `experimentos/` são históricos/opcionais e não são chamados
pelo fluxo principal, exceto `experimentos/forcas_do_mercado.py` e `experimentos/intervalo_confianca.py`, que o
`gerar_tudo.py` executa. `coletar_escalacoes_espn.py` (lento, retomável) só é necessário para
`experimentos/escalacao_oraculo.py`; `coletar_outras_competicoes.py` para `experimentos/competicoes_paralelas.py`.

### Opções

```
python gerar_tudo.py               # RODADA COMPLETA (recomendado, ~70 s): modelo principal, 3 modelos de mercado,
                                   # bootstrap, gráficos e página de rodadas, com o mesmo nº de simulações (200 mil)
python gerar_tudo.py --simulacoes 1000000 --times Corinthians Vitoria   # outro N e outros times
python gerar_tudo.py --foco Gremio Mirassol Coritiba                   # times em destaque na página de rodadas
python grafico_rodadas.py          # só a página de placares simulados por rodada (graficos/rodadas.html)
python simulacao_final.py          # só o modelo principal (gera também dados/distribuicao_posicoes.csv)
python simulacao_final.py --simulacoes 5000000   # qualquer nº de simulações (roda em lotes; ~5,5 s por milhão)
python simulacao_final.py --atualizar            # força baixar os dados de novo (senão usa o cache de 6 h)
python experimentos/intervalo_confianca.py   # opcional (~1 min): gera os intervalos de 95% usados nos gráficos
python grafico_z4.py Corinthians   # gráfico da posição final de um time (graficos/z4_corinthians.html)
```

```
python grafico_proximo_jogo.py Corinthians   # próximo jogo (adversário e mando vêm da agenda do ESPN)
```

**O que aparece na tela dos gráficos.** Os gráficos são montados a partir dos arquivos da última rodada e mostram,
além das probabilidades: o número de simulações (por modelo), o erro de simulação (Monte Carlo) do Z4, o
intervalo de 95% do bootstrap em cada barra, a **faixa entre os 4 modelos** (modelo principal e 3 de mercado, em
cores fixas), os dados usados (até que jogo, quantos jogos realizados e simulados), semente, ρ, data e hora de
geração e a descrição de cada modelo. Passando o mouse sobre uma barra aparece o valor de cada modelo. As partes
que dependem de arquivos opcionais (intervalos, modelos de mercado) são omitidas se eles não existirem; se as
rodadas tiverem tamanhos diferentes, a ficha avisa. Os arquivos da rodada ficam em `dados/`:
`metadados_modelo_principal.json`, `metadados_modelos.json`, `metadados_bootstrap.json`,
`distribuicao_posicoes_modelos.csv`, `forcas_times_modelos.csv`, `distribuicao_posicoes_ic.csv`.

## Estrutura

```
gerar_tudo.py               roda a rodada completa com um único nº de simulações e gera os gráficos
simulacao_final.py          modelo final (Poisson + Dixon-Coles, força com 3 temporadas anteriores)
grafico_z4.py               gráfico HTML da distribuição da posição final de um time (ex.: Corinthians)
grafico_proximo_jogo.py     gráfico HTML do próximo jogo de um time: placares, gols de cada lado, V/E/D
grafico_rodadas.py          página HTML com os placares simulados de todos os jogos que faltam, por rodada,
                            com times em destaque, filtro, tabela e a faixa entre os modelos
grafico_verificacao.py      página HTML de verificação: temporadas usadas, placares mais frequentes, jogos de cada time
                            (real × modelo) e a explicação do cálculo (Poisson, V/E/D, classificação)
coletar_escalacoes_espn.py  baixa as escalações e as estatísticas por jogador (gols, chutes, cartões) dos jogos de 2022-2026
                            no ESPN (retomável) para dados/escalacoes_espn.csv
complemento_espn.py         acrescenta aos resultados os jogos já encerrados no ESPN que o football-data não trouxe
coletar_outras_competicoes.py  baixa os jogos de Libertadores, Sul-Americana, Copa do Brasil etc.
dados/                      CSVs gerados pelos scripts (cópia local da fonte BRA_football_data.csv, jogos,
                            forças por time, distribuicao_posicoes.csv, outras_competicoes_2026.csv)
graficos/                   gráficos gerados por grafico_z4.py
versoes_anteriores/
  01_python_puro.py         Monte Carlo só com a biblioteca padrão (o melhor para entender o método)
  02_numpy_poisson.py       mesmo modelo, vetorizado com numpy, sem a correção de Dixon-Coles
  03_so_temporada_atual.py  Dixon-Coles com a força calculada só com 2026 (antes das temporadas passadas)
experimentos/               refinamentos testados (só temporadas_anteriores e quantas_temporadas ajudaram)
  decaimento_temporal.py        peso decrescente no tempo + backtest da meia-vida
  ajuste_mle_backtest.py        ajuste completo por máxima verossimilhança + backtest de 5 modelos
  sensibilidade_ultimos_jogos.py  resultado se a força usar só os últimos N jogos
  forma_recente.py              mistura temporada + forma recente (N, w) + backtest
  competicoes_paralelas.py      descanso, congestionamento, "ativo" e "eliminado" (outras competições)
  temporadas_anteriores.py      backtest 2013-2026: usar temporadas anteriores com peso w (FUNCIONOU)
  quantas_temporadas.py         quantas temporadas anteriores usar (1 a 5)
  intervalo_confianca.py        incerteza das probabilidades: erro de Monte Carlo + bootstrap (300 versões)
  backtest_fim_de_temporada.py  valida o modelo no cenário atual: 13 temporadas simuladas a 4 rodadas do fim
  forcas_do_mercado.py          forças ajustadas às odds de fechamento dos jogos já disputados + backtest
  moral_do_time.py              "moral" do time (último jogo, sequências, empates seguidos): sem ganho
  calibracao_empate.py          calibração do empate: ρ = 0 (aplicado) e fator de empate; Z4 por variante
  mando_por_time.py             mando de campo próprio de cada time (encolhido): sem ganho
  ajuste_encolhido.py           máxima verossimilhança com encolhimento: o ganho vem do encolhimento (aplicado)
  promovidos.py                 times sem histórico na Série A: prior específico não ajuda
  nivel_do_mando.py             nível do mando (média de gols casa/fora) só da temporada atual: sem ganho
  media_por_ano.py              cada gol dividido pela média da sua própria temporada: sem ganho
  forca_por_chutes.py           força dos times com "xG de chutes" (ESPN) misturado aos gols: ganho pequeno só no placar
  escalacao_oraculo.py          teste de teto: saber a escalação real do jogo melhora a previsão? (ver coletar_escalacoes_espn.py)
  grade_simulacoes.py           uma execução de N simulações (uma semente) sem sobrescrever o modelo; roda em paralelo
  analisar_grade.py             consolida a grade (200 mil a 2,5 milhões, 10 sementes cada): erro de Monte Carlo × N
```

`sensibilidade_ultimos_jogos.py`, `forma_recente.py`, `competicoes_paralelas.py` e `temporadas_anteriores.py`
importam funções de `ajuste_mle_backtest.py`; `quantas_temporadas.py` importa de `temporadas_anteriores.py`.

## O modelo (`simulacao_final.py`)

- Gols de cada time ~ Poisson(λ), com λ por jogo:
  `λ_mandante = ataque_mandante × defesa_visitante × média de gols do mandante da liga`
  `λ_visitante = ataque_visitante × defesa_mandante × média de gols do visitante da liga`
- Ataque e defesa de cada time = gols marcados / sofridos por jogo ÷ média da liga, calculados com
  a temporada atual (peso 1) e as 3 anteriores com peso 0,5, 0,25 e 0,125.
- **Encolhimento:** cada time recebe 10 jogos fictícios com desempenho médio da liga
  (`ataque = (gols marcados + 10 × média) / ((jogos + 10) × média)`, idem para a defesa). Quem tem pouco histórico
  é puxado para a média; é o caso dos promovidos sem Série A em 2023-2025 (Remo e Chapecoense em 2026, que só têm
  os 34 jogos do ano). Backtest 2016-2026 (`experimentos/ajuste_encolhido.py` e `promovidos.py`): log-placar
  +0,0064 ± 0,0017 por jogo, em 10 de 11 temporadas (log V/E/D +0,0009 ± 0,0014, dentro do ruído); nos jogos que
  envolvem um promovido, +0,0172 ± 0,0081. Um prior específico para promovidos (desempenho médio dos promovidos
  anteriores) ou mais jogos fictícios para eles **não** ajudaram. O ajuste por máxima verossimilhança que corrige
  pelo adversário enfrentado também não acrescentou nada além do encolhimento.
- Correção de Dixon-Coles nos placares 0x0, 0x1, 1x0, 1x1, com **ρ = 0** (Poisson independente). O ρ estimado
  nos jogos de 2026 (≈ −0,10) fazia o modelo prever empates demais (28,7% contra 26,5% reais); fora da amostra o ρ
  ótimo é ≈ +0,005, e ρ = 0 melhorou o log-placar em +0,0040 ± 0,0013 por jogo, em 11 de 14 temporadas
  (`experimentos/calibracao_empate.py`). Um fator de empate k não acrescentou nada.
- N simulações do restante do campeonato (200 mil por padrão); desempate: pontos, vitórias, saldo, gols pró.
- Z4 = probabilidade de terminar entre os 4 últimos (17º ao 20º) ao fim das 38 rodadas.

## Resultados (200 mil simulações, dados até 29/11/2026, 10 jogos restantes)

| | título | G4 | Z4 |
|---|---|---|---|
| Flamengo | 100% | 100% | 0% |
| Palmeiras, Cruzeiro, Fluminense | 0% | 100% | 0% |
| Athletico-PR, Bahia | 0% | 0% (G6: 100%) | 0% |
| Internacional | 0% | 0% | 84,3% |
| Grêmio | 0% | 0% | 60,8% |
| Botafogo | 0% | 0% | 36,4% |
| Mirassol | 0% | 0% | 18,5% |
| Corinthians | 0% | 0% | 0,0085% |

Remo e Chapecoense: 100% de rebaixamento (Remo tem 32 pontos e no máximo 35). Tabela completa na saída do script.

**Corinthians (14º, 44 pontos e 11 vitórias, 1 jogo: Remo x Corinthians).** Está empatado em pontos com Vitória
(12 vitórias, acima dele) e Mirassol (11 vitórias, abaixo pelo saldo). Não está matematicamente a salvo: uma busca
exaustiva dos resultados dos 10 jogos confirma que o Z4 é possível, mas exige que Botafogo, Internacional e Mirassol
o ultrapassem (Botafogo e Internacional vencendo, Mirassol empatando ou vencendo) e que o Corinthians perca do Remo
por uma goleada (da ordem de 7 gols de diferença, com saldos de 1 gol nos outros jogos), para o saldo cair abaixo
do do Internacional, que empataria com ele em pontos e em vitórias. Por isso o modelo dá ~0,01% e as tabelas
mostram 0,0%.

**Faixa entre os 4 modelos** (principal; mercado com 3 temporadas; mercado só 2026; mercado com decaimento de 120 d):

| Z4 | principal | mercado 3 temp. | mercado 2026 | mercado decaim. |
|---|---|---|---|---|
| Internacional | 84,3% | 80,2% | 81,6% | 81,9% |
| Grêmio | 60,8% | 59,1% | 60,7% | 60,3% |
| Botafogo | 36,4% | 40,8% | 40,7% | 40,5% |
| Mirassol | 18,5% | 19,9% | 17,1% | 17,3% |

Os resultados acima são os desta rodada; os números de Z4 citados nas seções de backtest e de ρ/encolhimento
abaixo são de rodadas anteriores (quando faltavam mais jogos) e não foram refeitos.

**Placares simulados por jogo.** `simulacao_final.py` grava em `dados/placares_simulados.csv` quantas vezes saiu cada
placar em cada jogo que falta; `grafico_rodadas.py` transforma isso em uma página por rodada. O ESPN não informa o
número da rodada: ele é inferido pela ordem dos jogos de cada time (hoje os 10 jogos que faltam formam
uma única rodada, a 38).

## O que foi testado e não ajudou (backtest em 238 jogos, só com jogos anteriores a cada data)

| refinamento | resultado |
|---|---|
| Peso decrescente no tempo (meia-vida 30 a 365 dias) | piora; quanto mais forte, pior |
| Ajuste completo por máxima verossimilhança | ligeiramente pior que o atalho (~2 erros padrão) |
| Correção de Dixon-Coles | neutra na previsão; corrige a frequência de empates |
| Forma recente (últimos 8 a 20 jogos), pura ou misturada | janelas curtas pioram; N=20 empata |
| Outras competições (descanso, jogos nos últimos 14 dias, "ativo", "eliminado") | nenhuma significativa (p de 0,06 a 0,74); todas pioram o backtest |

Conclusão: com ~34 jogos por time, a amostra é o gargalo, não a sofisticação do modelo.

## O que funcionou: temporadas anteriores (backtest em 3.860 jogos, 2013-2026)

Primeiro teste (`temporadas_anteriores.py`, 3.860 jogos, 2013-2026): usar as **2** temporadas anteriores, com
peso 0,5 (a anterior) e 0,25 (a retrasada), melhorou a previsão em **14 de 14 temporadas** (log-placar +0,039
± 0,005; RPS −0,004), inclusive em 2020 (pandemia) e nos anos de Copa. O ganho é maior no início da temporada.
Nos anos de Copa (2018 e 2022) o RPS não melhorou. Com 2 temporadas, o efeito em 2026 seria: título do Flamengo
83,5% -> 86,1%; Mirassol no Z4 21,0% -> 13,5%.

Quantas temporadas? (`experimentos/quantas_temporadas.py`, 2.743 jogos de 2017 a 2026, mesmas temporadas
para todas as configurações.) O ganho cresce e se achata: +0,038 com 1 temporada, +0,045 com 2, +0,048 com 3,
+0,049 com 4 e 5 (log-placar vs. só a temporada atual). Com w = 1 (sem peso decrescente) mais temporadas
pioram; com w = 0,5 ou 0,75 o ganho se acumula e depois estabiliza. A configuração aplicada em
`simulacao_final.py` é **3 temporadas, w = 0,5**, que melhorou em 10 de 10 temporadas (2017-2026).

Ressalvas (revisão independente): o erro padrão usado nesses testes trata os jogos como independentes; agrupando
por temporada ele sobe cerca de 1,4x no fim de campeonato. A conclusão "o passado ajuda" sobrevive com folga,
mas a escolha entre 2 e 5 temporadas (ganhos de +0,045 a +0,049) está dentro do ruído e foi feita pelo
máximo nos mesmos dados. Trate "3 temporadas, w = 0,5" como uma escolha razoável, não como a ótima.

## Incerteza das probabilidades (`experimentos/intervalo_confianca.py`)

- Erro de Monte Carlo com 1 milhão de simulações: ±0,05 a ±0,10 ponto percentual (com 200 mil: ±0,1 a ±0,2).
  Medido com 10 sementes independentes por tamanho (`grade_simulacoes.py` e `analisar_grade.py`): o desvio padrão
  do Z4 dos times em foco cai de 0,096 ponto (200 mil) para 0,043 (1 milhão) e 0,023 (2,5 milhões), como a teoria
  (1/√N). O número de simulações só afeta a precisão: contra a realidade dos jogos de 2026 já disputados, as
  previsões não mudam com N (acerto do resultado mais provável idêntico, 51,9%, de 200 mil a 2,5 milhões).
- Incerteza por a força dos times ser estimada com poucos jogos (bootstrap, intervalo de 95%): bem maior, e
  **não diminui com mais simulações** (os valores abaixo são os mesmos com 200 mil ou 1 milhão).

| | estimativa | intervalo 95% |
|---|---|---|
| Flamengo, título | 84,5% | 74,3% a 90,6% |
| Grêmio, Z4 | 55,2% | 41,8% a 65,1% |
| Corinthians, Z4 | 46,0% | 33,6% a 59,2% |
| Vitória, Z4 | 42,3% | 28,6% a 58,0% |
| Internacional, Z4 | 34,5% | 23,3% a 47,5% |
| Mirassol, Z4 | 13,0% | 6,8% a 20,7% |
| Coritiba, Z4 | 5,7% | 2,7% a 9,8% |

**Comparar times par a par.** A sobreposição dos intervalos de dois times não diz se eles diferem: os erros
de estimativa são correlacionados (numa mesma versão do bootstrap, quando um time sobe o outro desce). O
certo é olhar a diferença dentro de cada versão (diferença de P(Z4), em pontos percentuais):

| par | estimativa | intervalo 95% | P(dif > 0) |
|---|---|---|---|
| Grêmio − Corinthians | +9,3 | −16,4 a +26,5 | 76% |
| **Grêmio − Internacional** | +20,7 | **+0,9 a +35,3** | 98% |
| Grêmio − Vitória | +13,0 | −8,1 a +30,0 | 86% |
| **Grêmio − Mirassol** | +42,3 | **+22,6 a +55,9** | 100% |
| Corinthians − Internacional | +11,5 | −7,3 a +28,2 | 89% |
| Corinthians − Vitória | +3,7 | −17,0 a +24,7 | 67% |
| **Corinthians − Mirassol** | +33,0 | **+18,8 a +46,5** | 100% |
| Internacional − Vitória | −7,8 | −32,0 a +16,3 | 31% |
| **Internacional − Mirassol** | +21,5 | **+6,8 a +36,3** | 100% |
| **Vitória − Mirassol** | +29,3 | **+13,6 a +46,0** | 100% |

Em negrito, os pares cujo intervalo exclui zero. Na prática: o Mirassol tem risco menor que Grêmio, Corinthians,
Internacional e Vitória; o Grêmio tem risco um pouco maior que o Internacional (o intervalo mal exclui zero:
+0,9 a +35,3); entre Grêmio, Corinthians e Vitória, e entre Corinthians, Vitória e Internacional, a ordem não é firme.

**O que o bootstrap NÃO captura** (por isso é um piso para a incerteza real): ele sorteia jogos como se fossem
independentes e trata as temporadas passadas como medições sem viés da força atual. Ficam de fora a mudança real
de elenco e força entre temporadas (o passado pesa cerca de metade da base em 2026), a escolha de K e w, o ρ
(fixo em 0) e a variação da força dentro da temporada, além de lesões e troca de técnico.

## Validade para o cenário atual (fim de campeonato, 4 rodadas restantes)

`experimentos/backtest_fim_de_temporada.py`: para cada temporada de 2013 a 2025 (260 times-temporada), pega o
estado após 338 de 380 jogos, simula o resto e compara com o resultado real. Variantes: **A** modelo final,
**B** só a temporada atual, **C** times iguais (só a tabela e o mando de campo).

| | Brier Z4 | Brier título |
|---|---|---|
| A modelo final | 0,0468 | 0,0075 |
| B só temporada atual | 0,0446 | 0,0091 |
| C times iguais (só tabela) | 0,0459 | 0,0068 |

- **Calibração do Z4 (A):** boa. Previsto 0,1% / observado 0,6% (n=164), 5,4% / 7,7% (13), 18,9% / 15,8% (19),
  42,2% / 42,9% (21), 71,9% / 61,5% (13), 98,0% / 100% (30). A faixa de 60 a 90% mostra algum excesso de
  confiança (poucos casos). Um caso extremo real: o Ceará foi rebaixado em 2025 com 0% no corte (tinha 42
  pontos, fez 1 em 5 jogos e foi ultrapassado por quatro times).
- **A força dos times não melhora a previsão de fim de temporada:** A não é melhor que B nem que C (A vence B em
  4 de 13 temporadas e C em 7 de 13). Com 4 rodadas restantes a tabela atual decide quase tudo. Poucos
  eventos (52 rebaixamentos, 13 campeões): não há poder para afirmar que os modelos diferem.
- **2026 por variante** (Z4 A / B / C): Grêmio 59,0 / 57,5 / 56,9; Corinthians 48,4 / 44,7 / 53,4;
  Internacional 37,5 / 36,9 / 41,7; Vitória 29,6 / 29,8 / 20,0; Mirassol 14,0 / 21,0 / 17,5.
  Título do Flamengo: 85,6 / 83,4 / 80,6. A ordem geral se mantém, mas os valores mudam em até ~10 pontos.
  (Calculado **antes** de complementar Vitória 0 x 3 Fluminense: os valores atuais do modelo principal estão em
  "Resultados"; o que vale aqui é a comparação entre variantes.)

Revisão independente (Opus), com números medidos por ele e **não reproduzidos aqui**: contra as odds de
fechamento (AvgC, 3.302 jogos de 2015 a 2026), o modelo fica atrás do mercado (RPS 0,2077 contra 0,2002;
mercado melhor em 12 de 12 temporadas), e a diferença dobra nas 4 últimas rodadas (−0,0154 contra −0,0066):
nesse trecho o mandante venceu 52,4% (modelo 45,1%, mercado 47,9%) e houve 25,1% de empates (modelo 28,7%).
Isso sugere motivação/rodízio no fim de campeonato que o modelo não capta. Sensibilidades medidas por ele como
pequenas: mando de campo (±8 a 12%) move o Z4 em 2 a 3 pontos; ρ em ≤ 2 pontos.

**Alternativa testada: forças implícitas no mercado** (`experimentos/forcas_do_mercado.py`). Ataque, defesa e
mando ajustados (BFGS, gradiente analítico validado) para que as probabilidades V/E/D do modelo fiquem
próximas das odds médias de fechamento (margem removida) dos jogos já disputados; ρ fixo. Backtest
walk-forward, refit semanal, 2019-2026 (2.207 jogos). Diferença vs. o atalho atual, ± erro padrão:

| | log V/E/D | RPS |
|---|---|---|
| mercado, 3 temporadas | +0,0018 ± 0,0035 | −0,0004 ± 0,0010 |
| mercado, só temporada atual | +0,0059 ± 0,0036 | −0,0017 ± 0,0011 |
| mercado, decaimento 120 d | +0,0061 ± 0,0035 | −0,0018 ± 0,0010 |
| **o próprio mercado** (benchmark) | **+0,0231 ± 0,0044** | **−0,0071 ± 0,0014** |

Nas últimas 4 rodadas (280 jogos) as variantes de mercado **não** melhoram (−0,003 a −0,008 em log V/E/D, dentro
do ruído). Ou seja: ajustar forças constantes às odds fecha só ~25% da distância até o mercado; a vantagem do
mercado vem de informação específica de cada jogo (escalação, lesões, motivação), que forças fixas por time não
capturam. A fonte de agenda do ESPN não traz odds dos jogos futuros, então não dá para usar as odds reais dos
jogos restantes. Efeito em 2026 (Z4, modelo principal → mercado 3 temporadas / só 2026 / decaimento; dados
corrigidos, ρ = 0, encolhimento no modelo principal): Grêmio 55,2 → 60,0 / 63,8 / 63,9; Corinthians 46,0 → 38,7 /
31,8 / 32,8; Vitória 42,3 → 47,4 / 48,9 / 47,9; Internacional 34,5 → 28,6 / 32,6 / 32,6; Mirassol 13,0 → 15,4 /
13,4 / 13,3; título do Flamengo 84,5 → 88,1 / 90,3 / 90,2. (Os backtests do mercado acima foram medidos com ρ = −0,10; não foram refeitos.) Em particular, as forças do mercado **não** tratam o Corinthians como em colapso
(Z4 entre 32% e 39%).

Conclusão: o modelo é uma base válida e razoavelmente calibrada, mas as probabilidades devem ser apresentadas como
faixas, e distinções finas entre times na mesma briga não têm respaldo. Alternativas sugeridas, em ordem de valor:
forças implícitas nas odds de fechamento dos jogos já disputados; Dixon-Coles por máxima verossimilhança com
penalização e peso no tempo, validado em 2015-2026; ratings de espaço de estados/Elo (componente de ensemble);
covariáveis de fim de temporada. Pouco valor aqui: Poisson bivariado, binomial negativa, modelo ordinal.

## Limitações

- A força de cada time é constante dentro da temporada. O Corinthians, por exemplo, caiu de 1,91 pontos/jogo
  (abr–ago) para 0,42 (ago–nov); se parte disso é real, o risco de rebaixamento dele está subestimado.
  O backtest não confirmou ganho em usar a forma recente, mas tem poder limitado (238 jogos).
- O passado ajuda em média, mas times que mudaram muito de elenco podem ser exceção.
- O modelo ainda não usa as outras competições (os dados já foram coletados em
  `dados/outras_competicoes_2026.csv`), nem lesões ou trocas de técnico.
- Os dados de outras competições vêm de uma API pública não documentada do ESPN. Os estaduais têm
  cobertura parcial (só Carioca, Paulista, Mineiro e Gaúcho), as datas estão em UTC, e jogos de volta
  ainda não divulgados pela fonte não aparecem.
- Os jogos restantes são deduzidos pelos confrontos que ainda não aconteceram; as datas e a rodada (só para a
  página de rodadas) vêm do ESPN, e a rodada é inferida. Se um resultado ainda não estiver nem no football-data
  nem no ESPN, o jogo continua sendo simulado como pendente: confira a data de "dados até" na ficha dos gráficos.
- O estimador de força (gols ÷ média da liga, com 10 jogos fictícios) não ajusta pela força dos adversários
  enfrentados: testado (máxima verossimilhança com encolhimento), o ajuste não acrescentou nada além do
  encolhimento. Promovidos sem histórico (Remo e Chapecoense em 2026) só têm os 34 jogos do ano, puxados para a
  média pelos jogos fictícios; um prior específico para promovidos não ajudou no backtest. O viés tende a ser
  pequeno (a revisão independente achou gols previstos em 2026 de 1,55 em casa contra 1,54 real e 1,10 fora
  contra 1,13; número não reproduzido aqui).
- O ρ de Dixon-Coles está fixo em 0 desde que o teste fora da amostra mostrou que o ρ estimado nos jogos de
  2026 (≈ −0,10) superestimava os empates; os testes antigos (`temporadas_anteriores.py`, `quantas_temporadas.py`
  e o backtest de mercado) usaram ρ = −0,105 em todas as configurações, então as comparações entre elas seguem
  válidas, mas os valores absolutos de log-score mudam um pouco.
- Testes recentes (todos em `experimentos/`): `moral_do_time.py` ("moral": resultado do último jogo e sequências de
  empates não melhoram a previsão), `calibracao_empate.py` (ρ = 0 melhora; fator de empate não; Z4 muda ≤ 0,6 ponto),
  `mando_por_time.py` (mando próprio de cada time, encolhido: sem ganho), `ajuste_encolhido.py` (máxima
  verossimilhança com encolhimento: o ganho vem do encolhimento, não do ajuste pelo adversário) e `promovidos.py`
  (times sem histórico na Série A) e `nivel_do_mando.py` (média de gols de casa e fora calculada com a temporada
  atual em vez da média ponderada de 4 temporadas: pior no backtest, Z4 muda ≤ 0,2 ponto) e `media_por_ano.py`
  (cada gol dividido pela média da liga da própria temporada antes de ponderar: +0,0003 ± 0,0003, sem ganho;
  Z4 muda ≤ 0,9 ponto). Os backtests antigos (`temporadas_anteriores.py`, `quantas_temporadas.py` e o
  de mercado) foram medidos sem encolhimento; as comparações entre as configurações seguem válidas.
- Teste de teto da escalação (`escalacao_oraculo.py`, escalações reais do ESPN, 769 jogos de 2023-2026): a continuidade
  do time (fração dos titulares que estão entre os 11 mais usados nas últimas 10 partidas) melhora o log V/E/D em
  +0,0090 ± 0,0033 [0,0056 agrupado por temporada] (4 de 4 temporadas), mas o log-placar só +0,0072 ± 0,0043 (2 de 4),
  concentrado em 2025. É um teto (usa a escalação que de fato jogou); o ganho com escalações previstas seria menor.
- Força com chutes (`forca_por_chutes.py`, ESPN, 2022-2026; só 1.371 dos 1.859 jogos têm chutes registrados): "xG de chutes"
  (0,285 gol por chute no alvo; correlação 0,53 com os gols do jogo) misturado aos gols com peso w. Backtest 2023-2026
  (1.074 jogos): w = 25% dá log-placar +0,0028 ± 0,0012 (4 de 4 temporadas) mas log V/E/D +0,0002 ± 0,0009; pesos
  maiores pioram em 2024 e 2026. Z4 de 2026 muda ≤ 1,2 ponto com w = 25% (Internacional 34,5 → 33,3) e até 4,7 com w = 100%.
  Não aplicado no modelo principal.
- A página `graficos/verificacao.html` (`grafico_verificacao.py`) mostra como o modelo se saiu nos jogos de 2026
  já disputados (previstos sem ver o resultado) e explica o cálculo com números reais. Acertar o V/E/D mais
  provável dá cerca de 50% em 2013-2026 (mercado 52%, sempre o mandante 48%); o teto prático de um modelo só de
  gols é baixo.
- Desempate: pontos, vitórias, saldo, gols pró; empates nos quatro critérios (≈0,1% na fronteira 16º/17º) não
  usam confronto direto.

## Próximos passos possíveis

- Usar as temporadas anteriores também no ajuste por máxima verossimilhança.
- Refazer o teste das outras competições (descanso, "ativo", "eliminado") com as temporadas
  anteriores, que dariam bem mais jogos; hoje a coleta cobre só 2026.
