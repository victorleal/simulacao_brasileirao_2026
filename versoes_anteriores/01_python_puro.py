"""
Simulação de Monte Carlo do Campeonato Brasileiro (Série A) 2026.

Modelo: gols de cada time em cada jogo seguem uma distribuição de Poisson.
Só usa a biblioteca padrão do Python (random, math, csv, urllib), sem numpy/pandas.

Como rodar:
    python versoes_anteriores/01_python_puro.py

Passos:
    1. Baixa os resultados e salva em dados_2026.csv
    2. Calcula as médias de gols de cada time e salva em medias_times.csv
    3. Calcula o lambda (média de gols esperada) de cada jogo que falta
    4. Simula o resto do campeonato N_SIMULACOES vezes
    5. Mostra a probabilidade de título, G4, G6 e rebaixamento
"""

import csv
import math
from pathlib import Path
import random
import sys
import urllib.request

# ----------------------------------------------------------------------
# Configurações
# ----------------------------------------------------------------------
URL_DADOS = "https://www.football-data.co.uk/new/BRA.csv"
TEMPORADA = "2026"
PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"
PASTA_DADOS.mkdir(exist_ok=True)
ARQ_DADOS = PASTA_DADOS / "dados_2026.csv"
ARQ_MEDIAS = PASTA_DADOS / "medias_times.csv"

N_SIMULACOES = 20_000
SEMENTE = 42  # fixa o sorteio: mesma semente = mesmo resultado, sempre

sys.stdout.reconfigure(encoding="utf-8")


# ----------------------------------------------------------------------
# 1. DADOS
# ----------------------------------------------------------------------
def baixar_dados():
    """Baixa o CSV com todas as temporadas e guarda só a de 2026."""
    print("Baixando dados...")
    texto = urllib.request.urlopen(URL_DADOS).read().decode("utf-8")
    linhas = csv.DictReader(texto.splitlines())

    jogos = []
    for l in linhas:
        if l["League"] == "Serie A" and l["Season"] == TEMPORADA and l["HG"] != "":
            jogos.append({
                "data": l["Date"],
                "mandante": l["Home"],
                "visitante": l["Away"],
                "gols_mandante": int(l["HG"]),
                "gols_visitante": int(l["AG"]),
            })

    with open(ARQ_DADOS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=jogos[0].keys())
        w.writeheader()
        w.writerows(jogos)
    print(f"  {len(jogos)} jogos realizados salvos em {ARQ_DADOS}")
    return jogos


# ----------------------------------------------------------------------
# 2. FORÇA DE ATAQUE E DEFESA DE CADA TIME
# ----------------------------------------------------------------------
def calcular_forcas(jogos):
    """
    Para cada time calcula:
        gols_pro_jogo     = gols marcados / jogos
        gols_contra_jogo  = gols sofridos / jogos
        ataque            = gols_pro_jogo    / média de gols por time por jogo da liga
        defesa            = gols_contra_jogo / média de gols por time por jogo da liga
    Ataque 1,2 = marca 20% mais que o time médio.
    Defesa 0,8 = sofre 20% menos que o time médio (defesa boa = número baixo).
    Também calcula a média de gols dos mandantes e dos visitantes da liga,
    que é onde entra o fator "mando de campo".
    """
    total_gols_casa = sum(j["gols_mandante"] for j in jogos)
    total_gols_fora = sum(j["gols_visitante"] for j in jogos)
    media_casa = total_gols_casa / len(jogos)
    media_fora = total_gols_fora / len(jogos)
    media_liga = (total_gols_casa + total_gols_fora) / (2 * len(jogos))

    stats = {}
    for j in jogos:
        for time, pro, contra in (
            (j["mandante"], j["gols_mandante"], j["gols_visitante"]),
            (j["visitante"], j["gols_visitante"], j["gols_mandante"]),
        ):
            s = stats.setdefault(time, {"jogos": 0, "pro": 0, "contra": 0})
            s["jogos"] += 1
            s["pro"] += pro
            s["contra"] += contra

    for time, s in stats.items():
        s["gols_pro_jogo"] = s["pro"] / s["jogos"]
        s["gols_contra_jogo"] = s["contra"] / s["jogos"]
        s["ataque"] = s["gols_pro_jogo"] / media_liga
        s["defesa"] = s["gols_contra_jogo"] / media_liga

    with open(ARQ_MEDIAS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "jogos", "gols_pro", "gols_contra",
                    "gols_pro_por_jogo", "gols_contra_por_jogo", "ataque", "defesa"])
        for time, s in sorted(stats.items(), key=lambda x: -x[1]["ataque"]):
            w.writerow([time, s["jogos"], s["pro"], s["contra"],
                        round(s["gols_pro_jogo"], 3), round(s["gols_contra_jogo"], 3),
                        round(s["ataque"], 3), round(s["defesa"], 3)])
    print(f"  Médias por time salvas em {ARQ_MEDIAS}")
    print(f"  Média da liga: {media_casa:.2f} gols/jogo do mandante, "
          f"{media_fora:.2f} do visitante")
    return stats, media_casa, media_fora


# ----------------------------------------------------------------------
# 3. LAMBDA DE CADA JOGO
# ----------------------------------------------------------------------
def lambdas_do_jogo(mandante, visitante, stats, media_casa, media_fora):
    """
    lambda = número médio de gols esperado de um time NESTE jogo.
        lambda_mandante  = ataque_mandante  x defesa_visitante x média de gols do mandante da liga
        lambda_visitante = ataque_visitante x defesa_mandante  x média de gols do visitante da liga
    A diferença entre media_casa e media_fora é o fator mando de campo.
    """
    lam_casa = stats[mandante]["ataque"] * stats[visitante]["defesa"] * media_casa
    lam_fora = stats[visitante]["ataque"] * stats[mandante]["defesa"] * media_fora
    return lam_casa, lam_fora


def jogos_restantes(jogos, stats):
    """Todo time joga com todos os outros em casa e fora (38 rodadas).
    O que ainda não aparece nos resultados é o que falta jogar."""
    ja_jogados = {(j["mandante"], j["visitante"]) for j in jogos}
    return [(a, b) for a in stats for b in stats
            if a != b and (a, b) not in ja_jogados]


# ----------------------------------------------------------------------
# 4. MONTE CARLO
# ----------------------------------------------------------------------
def sortear_poisson(lam):
    """
    Sorteia um número de gols de uma Poisson(lambda) (algoritmo de Knuth).
    Ideia: multiplica números aleatórios entre 0 e 1 até o produto cair
    abaixo de e^(-lambda). Quantas multiplicações foram necessárias (menos 1)
    é o número de gols.
    """
    limite = math.exp(-lam)
    gols = 0
    produto = random.random()
    while produto > limite:
        gols += 1
        produto *= random.random()
    return gols


def tabela_atual(jogos, times):
    """Pontos, vitórias, saldo e gols pró de cada time com os jogos já feitos."""
    t = {x: {"pts": 0, "vit": 0, "gp": 0, "gc": 0} for x in times}
    for j in jogos:
        registrar_jogo(t, j["mandante"], j["visitante"],
                       j["gols_mandante"], j["gols_visitante"])
    return t


def registrar_jogo(tabela, casa, fora, gols_casa, gols_fora):
    tabela[casa]["gp"] += gols_casa
    tabela[casa]["gc"] += gols_fora
    tabela[fora]["gp"] += gols_fora
    tabela[fora]["gc"] += gols_casa
    if gols_casa > gols_fora:
        tabela[casa]["pts"] += 3
        tabela[casa]["vit"] += 1
    elif gols_casa < gols_fora:
        tabela[fora]["pts"] += 3
        tabela[fora]["vit"] += 1
    else:
        tabela[casa]["pts"] += 1
        tabela[fora]["pts"] += 1


def classificar(tabela):
    """Ordena pelos critérios do Brasileirão: pontos, vitórias, saldo, gols pró."""
    return sorted(
        tabela,
        key=lambda t: (tabela[t]["pts"], tabela[t]["vit"],
                       tabela[t]["gp"] - tabela[t]["gc"], tabela[t]["gp"]),
        reverse=True,
    )


def simular(jogos, restantes, stats, media_casa, media_fora):
    """
    Uma simulação = joga todos os jogos restantes uma vez (sorteando os gols)
    e vê como a tabela termina. Repete N_SIMULACOES vezes e conta quantas vezes
    cada time terminou em cada posição.
    """
    random.seed(SEMENTE)
    times = list(stats)
    base = tabela_atual(jogos, times)

    # lambda de cada jogo que falta (não muda entre simulações, calcula uma vez)
    lambdas = [(a, b, *lambdas_do_jogo(a, b, stats, media_casa, media_fora))
               for a, b in restantes]

    # posicoes[time][p] = quantas vezes o time terminou na posição p (0 = campeão)
    posicoes = {t: [0] * len(times) for t in times}
    soma_pontos = {t: 0 for t in times}

    for _ in range(N_SIMULACOES):
        tabela = {t: dict(v) for t, v in base.items()}  # cópia da tabela atual
        for casa, fora, lam_casa, lam_fora in lambdas:
            registrar_jogo(tabela, casa, fora,
                           sortear_poisson(lam_casa), sortear_poisson(lam_fora))
        for pos, t in enumerate(classificar(tabela)):
            posicoes[t][pos] += 1
        for t in times:
            soma_pontos[t] += tabela[t]["pts"]

    return base, posicoes, soma_pontos


# ----------------------------------------------------------------------
# 5. RESULTADOS
# ----------------------------------------------------------------------
def mostrar_resultados(base, posicoes, soma_pontos):
    n = N_SIMULACOES
    linhas = []
    for t, contagem in posicoes.items():
        linhas.append({
            "time": t,
            "pts_hoje": base[t]["pts"],
            "pts_medio": soma_pontos[t] / n,
            "titulo": contagem[0] / n,
            "g4": sum(contagem[:4]) / n,
            "g6": sum(contagem[:6]) / n,
            "z4": sum(contagem[-4:]) / n,
        })
    linhas.sort(key=lambda x: (-x["titulo"], -x["pts_medio"]))

    print(f"\nResultado de {n:,} simulações dos jogos que faltam:\n")
    print(f"{'Time':<16}{'Pts hoje':>9}{'Pts final':>10}{'Título':>9}"
          f"{'G4':>8}{'G6':>8}{'Z4':>8}")
    for l in linhas:
        print(f"{l['time']:<16}{l['pts_hoje']:>9}{l['pts_medio']:>10.1f}"
              f"{l['titulo']:>9.1%}{l['g4']:>8.1%}{l['g6']:>8.1%}{l['z4']:>8.1%}")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    jogos = baixar_dados()
    stats, media_casa, media_fora = calcular_forcas(jogos)
    restantes = jogos_restantes(jogos, stats)
    print(f"  Jogos que faltam: {len(restantes)}")
    base, posicoes, soma_pontos = simular(jogos, restantes, stats, media_casa, media_fora)
    mostrar_resultados(base, posicoes, soma_pontos)
