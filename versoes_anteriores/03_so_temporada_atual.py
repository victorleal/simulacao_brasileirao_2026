"""
Simulação de Monte Carlo do Brasileirão 2026 -- Dixon-Coles, força dos times só com a temporada atual.

(Versão anterior à que usa as temporadas passadas; mantida para comparação.)

Mesmo modelo da versão numpy (gols ~ Poisson, lambda por jogo a partir de ataque e defesa),
mas com a correção de Dixon-Coles (1997) nos placares baixos (0x0, 0x1, 1x0, 1x1):
os gols dos dois times deixam de ser independentes e passam a ter correlação rho.

    tau(0,0) = 1 - lambda*mu*rho        tau(0,1) = 1 + lambda*rho
    tau(1,0) = 1 + mu*rho               tau(1,1) = 1 - rho
    tau(x,y) = 1 nos demais placares

    P(x gols do mandante, y do visitante) = tau(x,y) * Poisson(x; lambda) * Poisson(y; mu)

lambda = média de gols do mandante no jogo, mu = média de gols do visitante.
rho é estimado dos jogos já realizados (máxima verossimilhança, busca em grade).

Como rodar:
    python versoes_anteriores/03_so_temporada_atual.py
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
MAX_GOLS = 10  # a tabela de placares vai de 0 a MAX_GOLS gols para cada time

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
media_casa = jogos["gols_mandante"].mean()
media_fora = jogos["gols_visitante"].mean()
media_liga = (media_casa + media_fora) / 2

como_mandante = jogos.rename(columns={"mandante": "time",
                                      "gols_mandante": "pro", "gols_visitante": "contra"})
como_visitante = jogos.rename(columns={"visitante": "time",
                                       "gols_visitante": "pro", "gols_mandante": "contra"})
por_time = pd.concat([como_mandante, como_visitante]).groupby("time").agg(
    jogos=("pro", "size"), gols_pro=("pro", "sum"), gols_contra=("contra", "sum"))
por_time["ataque"] = por_time["gols_pro"] / por_time["jogos"] / media_liga
por_time["defesa"] = por_time["gols_contra"] / por_time["jogos"] / media_liga
por_time.sort_values("ataque", ascending=False).round(3).to_csv(ARQ_MEDIAS)

times = list(por_time.index)
T = len(times)
indice = {t: i for i, t in enumerate(times)}
ataque = por_time["ataque"].to_numpy()
defesa = por_time["defesa"].to_numpy()


def lambdas(casa, fora):
    """lambda (mandante) e mu (visitante) de cada jogo; casa e fora são vetores de índices."""
    return (ataque[casa] * defesa[fora] * media_casa,
            ataque[fora] * defesa[casa] * media_fora)


# ----------------------------------------------------------------------
# 3. DIXON-COLES: TABELA DE PROBABILIDADE DE CADA PLACAR
# ----------------------------------------------------------------------
fatorial = np.array([math.factorial(k) for k in range(MAX_GOLS + 1)], dtype=float)
ks = np.arange(MAX_GOLS + 1)


def poisson_pmf(lam):
    """Probabilidade de 0, 1, ..., MAX_GOLS gols para cada lambda. Formato: (n_jogos, MAX_GOLS+1)."""
    lam = lam[:, None]
    return np.exp(-lam) * lam ** ks / fatorial


def tabela_placares(lam, mu, rho):
    """
    P[j, x, y] = probabilidade de o jogo j terminar x a y (mandante x visitante).
    Começa com duas Poisson independentes e aplica o fator tau nos 4 placares baixos.
    """
    P = poisson_pmf(lam)[:, :, None] * poisson_pmf(mu)[:, None, :]
    P[:, 0, 0] *= 1 - lam * mu * rho
    P[:, 0, 1] *= 1 + lam * rho
    P[:, 1, 0] *= 1 + mu * rho
    P[:, 1, 1] *= 1 - rho
    return P / P.sum(axis=(1, 2), keepdims=True)  # corrige o corte em MAX_GOLS


# ----------------------------------------------------------------------
# 4. ESTIMAR RHO COM OS JOGOS JÁ REALIZADOS
# ----------------------------------------------------------------------
c = np.array([indice[t] for t in jogos["mandante"]])
f = np.array([indice[t] for t in jogos["visitante"]])
x = jogos["gols_mandante"].to_numpy()
y = jogos["gols_visitante"].to_numpy()
lam_obs, mu_obs = lambdas(c, f)


def log_verossimilhanca(rho):
    """
    Soma de log(tau) dos jogos realizados. Só o tau depende de rho; o resto da
    verossimilhança (as Poisson) é igual para qualquer rho e não afeta qual rho é melhor.
    """
    tau = np.ones(len(x))
    tau[(x == 0) & (y == 0)] = (1 - lam_obs * mu_obs * rho)[(x == 0) & (y == 0)]
    tau[(x == 0) & (y == 1)] = (1 + lam_obs * rho)[(x == 0) & (y == 1)]
    tau[(x == 1) & (y == 0)] = (1 + mu_obs * rho)[(x == 1) & (y == 0)]
    tau[(x == 1) & (y == 1)] = (1 - rho)
    if np.any(tau <= 0):  # rho fora do intervalo permitido (probabilidade negativa)
        return -np.inf
    return np.log(tau).sum()


grade = np.linspace(-0.3, 0.3, 601)
rho = grade[np.argmax([log_verossimilhanca(r) for r in grade])]
print(f"rho estimado: {rho:.3f}  (0 = Poisson independente)")

# Diagnóstico: o modelo com rho prevê melhor os empates e os placares baixos?
P_ind = tabela_placares(lam_obs, mu_obs, 0.0)
P_dc = tabela_placares(lam_obs, mu_obs, rho)
print("\nFrequência nos jogos já realizados vs. o que cada modelo previa:")
print(f"{'':<12}{'real':>8}{'Poisson':>10}{'Dixon-Coles':>13}")
for nome, mask, cel in [("Empates", x == y, None), ("0x0", (x == 0) & (y == 0), (0, 0)),
                        ("1x1", (x == 1) & (y == 1), (1, 1)),
                        ("1x0 ou 0x1", ((x == 1) & (y == 0)) | ((x == 0) & (y == 1)), "um")]:
    if cel is None:
        prev = lambda P: np.trace(P, axis1=1, axis2=2).mean()
    elif cel == "um":
        prev = lambda P: (P[:, 1, 0] + P[:, 0, 1]).mean()
    else:
        prev = lambda P, cel=cel: P[:, cel[0], cel[1]].mean()
    print(f"{nome:<12}{mask.mean():>8.1%}{prev(P_ind):>10.1%}{prev(P_dc):>13.1%}")

# ----------------------------------------------------------------------
# 5. JOGOS QUE FALTAM
# ----------------------------------------------------------------------
ja_jogados = set(zip(jogos["mandante"], jogos["visitante"]))
restantes = [(a, b) for a, b in itertools.permutations(times, 2)
             if (a, b) not in ja_jogados]
J = len(restantes)
print(f"\nJogos que faltam: {J}")

casa = np.array([indice[a] for a, _ in restantes])
fora = np.array([indice[b] for _, b in restantes])
lam_casa, lam_fora = lambdas(casa, fora)

# ----------------------------------------------------------------------
# 6. MONTE CARLO
# ----------------------------------------------------------------------
rng = np.random.default_rng(SEMENTE)

# Cada jogo tem uma tabela de (MAX_GOLS+1)^2 placares possíveis. Sorteia-se o placar
# inteiro dessa tabela, em vez de sortear os gols de cada time separadamente.
P = tabela_placares(lam_casa, lam_fora, rho).reshape(J, -1)  # um vetor de placares por jogo
n_placares = MAX_GOLS + 1
gols_casa = np.empty((N_SIMULACOES, J), dtype=int)
gols_fora = np.empty((N_SIMULACOES, J), dtype=int)
for j in range(J):
    placar = rng.choice(P.shape[1], size=N_SIMULACOES, p=P[j])
    gols_casa[:, j] = placar // n_placares  # linha da tabela = gols do mandante
    gols_fora[:, j] = placar % n_placares   # coluna da tabela = gols do visitante

vit_casa = gols_casa > gols_fora
vit_fora = gols_fora > gols_casa
empate = gols_casa == gols_fora

M_casa = np.eye(T)[casa]
M_fora = np.eye(T)[fora]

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

# Desempate: pontos, vitórias, saldo, gols pró (juntos em um único número para ordenar)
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

print(f"\nResultado de {N_SIMULACOES:,} simulações dos jogos que faltam (Dixon-Coles):\n")
print(resultado.to_string(formatters={
    "pts_final": "{:.1f}".format,
    **{c: "{:.1%}".format for c in ["titulo", "g4", "g6", "z4"]}}))
