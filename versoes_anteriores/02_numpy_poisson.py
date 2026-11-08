"""
Simulação de Monte Carlo do Brasileirão 2026 -- versão com numpy e pandas.

Mesmo modelo da versão em Python puro (simulacao_brasileirao.py): gols ~ Poisson(lambda),
com lambda por jogo calculado a partir do ataque e da defesa de cada time.
A diferença é que aqui as N simulações são sorteadas todas de uma vez (vetorizado).

Como rodar:
    python versoes_anteriores/02_numpy_poisson.py
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

URL_DADOS = "https://www.football-data.co.uk/new/BRA.csv"
TEMPORADA = 2026
PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"
PASTA_DADOS.mkdir(exist_ok=True)
ARQ_DADOS = PASTA_DADOS / "dados_2026.csv"
ARQ_MEDIAS = PASTA_DADOS / "medias_times.csv"

N_SIMULACOES = 100_000
SEMENTE = 42

# ----------------------------------------------------------------------
# 1. DADOS
# ----------------------------------------------------------------------
bruto = pd.read_csv(URL_DADOS)
jogos = bruto[(bruto["League"] == "Serie A") & (bruto["Season"] == TEMPORADA)
              & bruto["HG"].notna()]
jogos = pd.DataFrame({
    "data": jogos["Date"],
    "mandante": jogos["Home"],
    "visitante": jogos["Away"],
    "gols_mandante": jogos["HG"].astype(int),
    "gols_visitante": jogos["AG"].astype(int),
})
jogos.to_csv(ARQ_DADOS, index=False)
print(f"{len(jogos)} jogos realizados salvos em {ARQ_DADOS}")

# ----------------------------------------------------------------------
# 2. ATAQUE E DEFESA DE CADA TIME
# ----------------------------------------------------------------------
media_casa = jogos["gols_mandante"].mean()   # gols do mandante por jogo na liga
media_fora = jogos["gols_visitante"].mean()  # gols do visitante por jogo na liga
media_liga = (media_casa + media_fora) / 2

# uma linha por (time, jogo): gols marcados e sofridos, seja como mandante ou visitante
como_mandante = jogos.rename(columns={"mandante": "time",
                                      "gols_mandante": "pro", "gols_visitante": "contra"})
como_visitante = jogos.rename(columns={"visitante": "time",
                                       "gols_visitante": "pro", "gols_mandante": "contra"})
por_time = pd.concat([como_mandante, como_visitante]).groupby("time").agg(
    jogos=("pro", "size"), gols_pro=("pro", "sum"), gols_contra=("contra", "sum"))

por_time["ataque"] = por_time["gols_pro"] / por_time["jogos"] / media_liga
por_time["defesa"] = por_time["gols_contra"] / por_time["jogos"] / media_liga
por_time.sort_values("ataque", ascending=False).round(3).to_csv(ARQ_MEDIAS)
print(f"Médias por time salvas em {ARQ_MEDIAS}")

times = list(por_time.index)
T = len(times)
indice = {t: i for i, t in enumerate(times)}

# ----------------------------------------------------------------------
# 3. JOGOS QUE FALTAM E LAMBDA DE CADA UM
# ----------------------------------------------------------------------
ja_jogados = set(zip(jogos["mandante"], jogos["visitante"]))
restantes = [(a, b) for a, b in itertools.permutations(times, 2)
             if (a, b) not in ja_jogados]
J = len(restantes)
print(f"Jogos que faltam: {J}")

casa = np.array([indice[a] for a, _ in restantes])   # índice do mandante de cada jogo
fora = np.array([indice[b] for _, b in restantes])   # índice do visitante de cada jogo

ataque = por_time["ataque"].to_numpy()
defesa = por_time["defesa"].to_numpy()
lam_casa = ataque[casa] * defesa[fora] * media_casa  # vetor com J lambdas
lam_fora = ataque[fora] * defesa[casa] * media_fora

# ----------------------------------------------------------------------
# 4. MONTE CARLO (todas as simulações de uma vez)
# ----------------------------------------------------------------------
rng = np.random.default_rng(SEMENTE)

# gols[s, j] = gols no jogo j na simulação s. Matriz de N_SIMULACOES x J.
gols_casa = rng.poisson(lam_casa, size=(N_SIMULACOES, J))
gols_fora = rng.poisson(lam_fora, size=(N_SIMULACOES, J))

vit_casa = gols_casa > gols_fora
vit_fora = gols_fora > gols_casa
empate = gols_casa == gols_fora

# Matrizes J x T que dizem "o jogo j tem o time t como mandante / visitante".
# Multiplicar por elas soma o resultado de cada jogo na linha do time certo.
M_casa = np.eye(T)[casa]
M_fora = np.eye(T)[fora]

# tabela de hoje
base = pd.DataFrame(0, index=times, columns=["pts", "vit", "gp", "gc"])
for _, j in jogos.iterrows():
    for time, pro, contra in ((j["mandante"], j["gols_mandante"], j["gols_visitante"]),
                              (j["visitante"], j["gols_visitante"], j["gols_mandante"])):
        base.loc[time, "gp"] += pro
        base.loc[time, "gc"] += contra
        base.loc[time, "pts"] += 3 if pro > contra else (1 if pro == contra else 0)
        base.loc[time, "vit"] += pro > contra

# tabela final de cada simulação: matriz N_SIMULACOES x T
pts = base["pts"].to_numpy() + (3 * vit_casa + empate) @ M_casa + (3 * vit_fora + empate) @ M_fora
vit = base["vit"].to_numpy() + vit_casa @ M_casa + vit_fora @ M_fora
gp = base["gp"].to_numpy() + gols_casa @ M_casa + gols_fora @ M_fora
gc = base["gc"].to_numpy() + gols_fora @ M_casa + gols_casa @ M_fora

# Critério de desempate: pontos, vitórias, saldo, gols pró.
# Junta os 4 critérios em um único número, para ordenar de uma vez.
chave = (pts.astype(np.int64) * 10**12 + vit.astype(np.int64) * 10**9
         + (gp - gc + 1000).astype(np.int64) * 10**4 + gp.astype(np.int64))
ordem = np.argsort(-chave, axis=1)          # times do 1º ao último em cada simulação
posicao = np.argsort(ordem, axis=1)         # posição (0 = campeão) de cada time

# ----------------------------------------------------------------------
# 5. RESULTADOS
# ----------------------------------------------------------------------
resultado = pd.DataFrame({
    "pts_hoje": base["pts"].to_numpy(),
    "pts_final": pts.mean(axis=0),
    "titulo": (posicao == 0).mean(axis=0),
    "g4": (posicao < 4).mean(axis=0),
    "g6": (posicao < 6).mean(axis=0),
    "z4": (posicao >= T - 4).mean(axis=0),
}, index=times).sort_values(["titulo", "pts_final"], ascending=False)

print(f"\nResultado de {N_SIMULACOES:,} simulações dos jogos que faltam:\n")
print(resultado.to_string(formatters={
    "pts_final": "{:.1f}".format,
    **{c: "{:.1%}".format for c in ["titulo", "g4", "g6", "z4"]}}))
