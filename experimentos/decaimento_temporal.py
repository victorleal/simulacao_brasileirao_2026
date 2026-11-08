"""
Simulação de Monte Carlo do Brasileirão 2026 -- Dixon-Coles com peso decrescente no tempo.

Mesmo modelo da versão Dixon-Coles, mas jogos recentes pesam mais que jogos antigos
ao calcular ataque, defesa, médias da liga e rho:

    peso do jogo = 0,5 ** (dias desde o jogo / meia_vida)

Um jogo com idade igual à meia-vida vale metade de um jogo de hoje.
A meia-vida é escolhida por um backtest: para cada jogo (a partir do 100º), o modelo
é ajustado só com os jogos ANTERIORES e mede-se quanta probabilidade ele dava ao que
realmente aconteceu. A meia-vida com a melhor nota é usada na simulação.

Como rodar:
    python experimentos/decaimento_temporal.py
"""

import itertools
import math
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
MAX_GOLS = 10
MEIAS_VIDAS = [np.inf, 365, 180, 120, 90, 60, 45, 30]  # candidatas, em dias (inf = sem decaimento)
JOGOS_MINIMOS_BACKTEST = 100                            # só testa jogos com pelo menos isso de histórico
GRADE_RHO = np.linspace(-0.3, 0.3, 601)

# ----------------------------------------------------------------------
# 1. DADOS
# ----------------------------------------------------------------------
bruto = pd.read_csv(URL_DADOS)
jogos = bruto[(bruto["League"] == "Serie A") & (bruto["Season"] == TEMPORADA)
              & bruto["HG"].notna()]
jogos = pd.DataFrame({
    "data": pd.to_datetime(jogos["Date"], format="%d/%m/%Y"),
    "mandante": jogos["Home"],
    "visitante": jogos["Away"],
    "gols_mandante": jogos["HG"].astype(int),
    "gols_visitante": jogos["AG"].astype(int),
}).sort_values("data", kind="stable").reset_index(drop=True)
jogos.to_csv(ARQ_DADOS, index=False)
print(f"{len(jogos)} jogos realizados salvos em {ARQ_DADOS} "
      f"({jogos['data'].min():%d/%m/%Y} a {jogos['data'].max():%d/%m/%Y})")

times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
T = len(times)
indice = {t: i for i, t in enumerate(times)}

dias = (jogos["data"] - jogos["data"].min()).dt.days.to_numpy()  # dia de cada jogo
c = jogos["mandante"].map(indice).to_numpy()
f = jogos["visitante"].map(indice).to_numpy()
x = jogos["gols_mandante"].to_numpy()
y = jogos["gols_visitante"].to_numpy()

# ----------------------------------------------------------------------
# 2. MODELO: ATAQUE, DEFESA E RHO COM PESOS
# ----------------------------------------------------------------------
fatorial = np.array([math.factorial(k) for k in range(MAX_GOLS + 1)], dtype=float)
ks = np.arange(MAX_GOLS + 1)


def poisson_pmf(lam):
    lam = lam[:, None]
    return np.exp(-lam) * lam ** ks / fatorial


def tabela_placares(lam, mu, rho):
    """P[j, x, y] = probabilidade do jogo j terminar x a y (Poisson + correção de Dixon-Coles)."""
    P = poisson_pmf(lam)[:, :, None] * poisson_pmf(mu)[:, None, :]
    P[:, 0, 0] *= 1 - lam * mu * rho
    P[:, 0, 1] *= 1 + lam * rho
    P[:, 1, 0] *= 1 + mu * rho
    P[:, 1, 1] *= 1 - rho
    return P / P.sum(axis=(1, 2), keepdims=True)


def ajustar(treino, dia_ref, meia_vida):
    """
    Estima o modelo usando só os jogos de índice `treino` (um vetor de índices),
    com pesos que decaem conforme a distância até `dia_ref`.
    Devolve: ataque, defesa, média de gols do mandante, do visitante e rho.
    """
    cc, ff, xx, yy = c[treino], f[treino], x[treino], y[treino]
    w = 0.5 ** ((dia_ref - dias[treino]) / meia_vida)  # meia_vida = inf -> peso 1

    # médias da liga ponderadas
    media_casa = (w * xx).sum() / w.sum()
    media_fora = (w * yy).sum() / w.sum()
    media_liga = (media_casa + media_fora) / 2

    # gols marcados, sofridos e "jogos" (ponderados) de cada time, como mandante + visitante
    pro = np.bincount(cc, w * xx, T) + np.bincount(ff, w * yy, T)
    contra = np.bincount(cc, w * yy, T) + np.bincount(ff, w * xx, T)
    peso = np.bincount(cc, w, T) + np.bincount(ff, w, T)
    ataque = pro / peso / media_liga
    defesa = contra / peso / media_liga

    # rho: máxima verossimilhança ponderada (só o tau depende de rho)
    lam = ataque[cc] * defesa[ff] * media_casa
    mu = ataque[ff] * defesa[cc] * media_fora
    r = GRADE_RHO[:, None]
    tau = np.ones((len(GRADE_RHO), len(xx)))
    m00, m01, m10, m11 = (xx == 0) & (yy == 0), (xx == 0) & (yy == 1), \
                         (xx == 1) & (yy == 0), (xx == 1) & (yy == 1)
    tau[:, m00] = 1 - r * (lam * mu)[m00]
    tau[:, m01] = 1 + r * lam[m01]
    tau[:, m10] = 1 + r * mu[m10]
    tau[:, m11] = 1 - r
    ll = np.where((tau > 0).all(axis=1),
                  (w * np.log(np.where(tau > 0, tau, 1))).sum(axis=1), -np.inf)
    rho = GRADE_RHO[np.argmax(ll)]
    return ataque, defesa, media_casa, media_fora, rho


# ----------------------------------------------------------------------
# 3. BACKTEST: QUAL MEIA-VIDA PREVÊ MELHOR?
# ----------------------------------------------------------------------
print("\nBacktest (cada jogo é previsto só com os jogos anteriores a ele):")
print(f"{'meia-vida':>10}{'log-score placar':>18}{'log-score resultado':>21}")

notas = {}
for mv in MEIAS_VIDAS:
    ls_placar, ls_resultado = [], []
    for i in range(JOGOS_MINIMOS_BACKTEST, len(jogos)):
        treino = np.where(dias < dias[i])[0]       # só jogos de dias anteriores
        if len(treino) < JOGOS_MINIMOS_BACKTEST:
            continue
        ataque, defesa, mc, mf, rho = ajustar(treino, dias[i], mv)
        lam = np.array([ataque[c[i]] * defesa[f[i]] * mc])
        mu = np.array([ataque[f[i]] * defesa[c[i]] * mf])
        P = tabela_placares(lam, mu, rho)[0]
        ls_placar.append(np.log(P[min(x[i], MAX_GOLS), min(y[i], MAX_GOLS)]))
        p_resultado = [np.tril(P, -1).sum(), np.trace(P), np.triu(P, 1).sum()]  # V, E, D do mandante
        ls_resultado.append(np.log(p_resultado[0 if x[i] > y[i] else 1 if x[i] == y[i] else 2]))
    notas[mv] = (np.mean(ls_placar), np.mean(ls_resultado))
    nome = "sem decaim." if mv == np.inf else f"{mv:.0f} dias"
    print(f"{nome:>10}{notas[mv][0]:>18.4f}{notas[mv][1]:>21.4f}")

melhor = max(notas, key=lambda mv: notas[mv][0])  # critério: log-score do placar (maior = melhor)
print(f"\nMelhor meia-vida pelo placar: "
      f"{'sem decaimento' if melhor == np.inf else f'{melhor:.0f} dias'}")
print("(log-score é o log da probabilidade dada ao que aconteceu: quanto mais perto de 0, melhor)")

# ----------------------------------------------------------------------
# 4. AJUSTE FINAL (usando todos os jogos, referência = dia seguinte ao último jogo)
# ----------------------------------------------------------------------
dia_hoje = dias.max() + 1
ataque, defesa, media_casa, media_fora, rho = ajustar(np.arange(len(jogos)), dia_hoje, melhor)
print(f"\nAjuste final: rho = {rho:.3f}, média de gols mandante/visitante = "
      f"{media_casa:.2f}/{media_fora:.2f}")

pd.DataFrame({"ataque": ataque, "defesa": defesa}, index=times).sort_values(
    "ataque", ascending=False).round(3).to_csv(ARQ_MEDIAS)

# ----------------------------------------------------------------------
# 5. JOGOS QUE FALTAM
# ----------------------------------------------------------------------
ja_jogados = set(zip(jogos["mandante"], jogos["visitante"]))
restantes = [(a, b) for a, b in itertools.permutations(times, 2) if (a, b) not in ja_jogados]
J = len(restantes)
print(f"Jogos que faltam: {J}")

casa = np.array([indice[a] for a, _ in restantes])
fora = np.array([indice[b] for _, b in restantes])
lam_casa = ataque[casa] * defesa[fora] * media_casa
lam_fora = ataque[fora] * defesa[casa] * media_fora

# ----------------------------------------------------------------------
# 6. MONTE CARLO
# ----------------------------------------------------------------------
rng = np.random.default_rng(SEMENTE)

P = tabela_placares(lam_casa, lam_fora, rho).reshape(J, -1)
n_placares = MAX_GOLS + 1
gols_casa = np.empty((N_SIMULACOES, J), dtype=int)
gols_fora = np.empty((N_SIMULACOES, J), dtype=int)
for j in range(J):
    placar = rng.choice(P.shape[1], size=N_SIMULACOES, p=P[j])
    gols_casa[:, j] = placar // n_placares
    gols_fora[:, j] = placar % n_placares

vit_casa = gols_casa > gols_fora
vit_fora = gols_fora > gols_casa
empate = gols_casa == gols_fora

M_casa = np.eye(T)[casa]
M_fora = np.eye(T)[fora]

# tabela de hoje (os pontos reais NÃO são ponderados: só a força dos times é)
base = pd.DataFrame(0, index=times, columns=["pts", "vit", "gp", "gc"])
for _, j in jogos.iterrows():
    for time, pro, contra in ((j["mandante"], j["gols_mandante"], j["gols_visitante"]),
                              (j["visitante"], j["gols_visitante"], j["gols_mandante"])):
        base.loc[time, "gp"] += pro
        base.loc[time, "gc"] += contra
        base.loc[time, "pts"] += 3 if pro > contra else (1 if pro == contra else 0)
        base.loc[time, "vit"] += pro > contra

pts = base["pts"].to_numpy() + (3 * vit_casa + empate) @ M_casa + (3 * vit_fora + empate) @ M_fora
vit = base["vit"].to_numpy() + vit_casa @ M_casa + vit_fora @ M_fora
gp = base["gp"].to_numpy() + gols_casa @ M_casa + gols_fora @ M_fora
gc = base["gc"].to_numpy() + gols_fora @ M_casa + gols_casa @ M_fora

chave = (pts.astype(np.int64) * 10**12 + vit.astype(np.int64) * 10**9
         + (gp - gc + 1000).astype(np.int64) * 10**4 + gp.astype(np.int64))
ordem = np.argsort(-chave, axis=1)
posicao = np.argsort(ordem, axis=1)

# ----------------------------------------------------------------------
# 7. RESULTADOS
# ----------------------------------------------------------------------
resultado = pd.DataFrame({
    "pts_hoje": base["pts"].to_numpy(),
    "pts_final": pts.mean(axis=0),
    "titulo": (posicao == 0).mean(axis=0),
    "g4": (posicao < 4).mean(axis=0),
    "g6": (posicao < 6).mean(axis=0),
    "z4": (posicao >= T - 4).mean(axis=0),
}, index=times).sort_values(["titulo", "pts_final"], ascending=False)

print(f"\nResultado de {N_SIMULACOES:,} simulações (Dixon-Coles + decaimento de "
      f"{'nenhum' if melhor == np.inf else f'{melhor:.0f} dias'}):\n")
print(resultado.to_string(formatters={
    "pts_final": "{:.1f}".format,
    **{c: "{:.1%}".format for c in ["titulo", "g4", "g6", "z4"]}}))
