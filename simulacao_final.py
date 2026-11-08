"""
Simulação de Monte Carlo do Brasileirão 2026 -- modelo final.

Gols ~ Poisson(lambda), com lambda por jogo calculado a partir do ataque e da defesa de cada time.
A força dos times usa a temporada atual (peso 1) e as 3 anteriores com peso decrescente:
a anterior pesa 0,5, a retrasada 0,25 e a de três anos atrás 0,125. Backtest em 2013-2026
(experimentos/temporadas_anteriores.py e quantas_temporadas.py): melhorou a previsão em todas
as temporadas testadas, inclusive 2020 (pandemia) e anos de Copa.

Cada time recebe ainda 10 jogos fictícios com desempenho médio da liga (encolhimento): quem não tem histórico
na Série A, como os promovidos, é puxado para a média (ver JOGOS_FICTICIOS abaixo).

Inclui a correção de Dixon-Coles (1997) nos placares baixos (0x0, 0x1, 1x0, 1x1):
os gols dos dois times deixam de ser independentes e passam a ter correlação rho.

    tau(0,0) = 1 - lambda*mu*rho        tau(0,1) = 1 + lambda*rho
    tau(1,0) = 1 + mu*rho               tau(1,1) = 1 - rho
    tau(x,y) = 1 nos demais placares

    P(x gols do mandante, y do visitante) = tau(x,y) * Poisson(x; lambda) * Poisson(y; mu)

lambda = média de gols do mandante no jogo, mu = média de gols do visitante.
rho = 0 (Poisson independente): o rho estimado dos jogos já realizados (~ -0,10) superestima os empates;
fora da amostra o rho ótimo é ~ 0 (ver comentário em RHO_USADO e experimentos/calibracao_empate.py).

Como rodar:
    python simulacao_final.py
"""

import csv
import datetime as dt
import itertools
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import complemento_espn

URL_DADOS = "https://www.football-data.co.uk/new/BRA.csv"
TEMPORADA = 2026
TEMPORADAS_ANTERIORES = 3  # quantas temporadas passadas entram no cálculo da força dos times
PESO_ANTERIOR = 0.5        # a temporada k anos atrás pesa PESO_ANTERIOR ** k (a atual pesa 1)
PASTA_DADOS = Path(__file__).resolve().parent / "dados"
PASTA_DADOS.mkdir(exist_ok=True)
ARQ_DADOS = PASTA_DADOS / "dados_2026.csv"
ARQ_MEDIAS = PASTA_DADOS / "forcas_times.csv"
ARQ_CACHE = PASTA_DADOS / "BRA_football_data.csv"  # cópia local do CSV da fonte
CACHE_HORAS = 6                                    # reaproveita a cópia por esse tempo

N_SIMULACOES = 200_000
if "--simulacoes" in sys.argv:                     # ex.: python simulacao_final.py --simulacoes 5000000
    N_SIMULACOES = int(sys.argv[sys.argv.index("--simulacoes") + 1])
TAMANHO_LOTE = 250_000  # simulações por lote: a memória fica constante, qualquer N cabe
SEMENTE = 42
MAX_GOLS = 10  # a tabela de placares vai de 0 a MAX_GOLS gols para cada time

# ----------------------------------------------------------------------
# 1. DADOS
# ----------------------------------------------------------------------
def ler_dados_brutos():
    """CSV da fonte com todas as temporadas. Fica em cache por CACHE_HORAS para não baixar a cada
    execução (o download leva ~2 s); `--atualizar` força um novo download."""
    idade_h = (time.time() - ARQ_CACHE.stat().st_mtime) / 3600 if ARQ_CACHE.exists() else None
    if idade_h is None or idade_h > CACHE_HORAS or "--atualizar" in sys.argv:
        print("Baixando dados da fonte...")
        with urllib.request.urlopen(URL_DADOS, timeout=60) as r:
            ARQ_CACHE.write_bytes(r.read())
    else:
        print(f"Usando dados em cache (baixados há {idade_h:.1f} h; use --atualizar para baixar de novo)")
    return pd.read_csv(ARQ_CACHE)


bruto = ler_dados_brutos()
selecao = bruto[(bruto["League"] == "Serie A") & bruto["HG"].notna()
                & bruto["Season"].between(TEMPORADA - TEMPORADAS_ANTERIORES, TEMPORADA)]
historico = pd.DataFrame({
    "temporada": selecao["Season"].astype(int),
    "data": selecao["Date"],
    "mandante": selecao["Home"],
    "visitante": selecao["Away"],
    "gols_mandante": selecao["HG"].astype(int),
    "gols_visitante": selecao["AG"].astype(int),
})
# O football-data atualiza com atraso: jogos já encerrados no ESPN e ainda ausentes dos resultados são
# complementados (senão o modelo simularia um jogo que já aconteceu). `--sem-complemento` desliga.
complementados = []
if "--sem-complemento" not in sys.argv:
    pares_atuais = set(zip(historico.loc[historico["temporada"] == TEMPORADA, "mandante"],
                           historico.loc[historico["temporada"] == TEMPORADA, "visitante"]))
    complementados = complemento_espn.jogos_faltantes(pares_atuais)
    if complementados:
        historico = pd.concat([historico, pd.DataFrame({
            "temporada": TEMPORADA,
            "data": [f"{j['data']:%d/%m/%Y}" for j in complementados],
            "mandante": [j["mandante"] for j in complementados],
            "visitante": [j["visitante"] for j in complementados],
            "gols_mandante": [j["gols_mandante"] for j in complementados],
            "gols_visitante": [j["gols_visitante"] for j in complementados],
        })], ignore_index=True)
        for j in complementados:
            print(f"Resultado complementado do ESPN (ainda não estava no football-data): "
                  f"{j['mandante']} {j['gols_mandante']} x {j['gols_visitante']} {j['visitante']} ({j['data']:%d/%m/%Y})")

jogos = historico[historico["temporada"] == TEMPORADA].drop(columns="temporada").reset_index(drop=True)
jogos.to_csv(ARQ_DADOS, index=False)
print(f"{len(jogos)} jogos de {TEMPORADA} salvos em {ARQ_DADOS} "
      f"(+ {len(historico) - len(jogos)} jogos das {TEMPORADAS_ANTERIORES} temporadas anteriores)")

# ----------------------------------------------------------------------
# 2. ATAQUE E DEFESA DE CADA TIME (com peso decrescente nas temporadas anteriores)
# ----------------------------------------------------------------------
# peso de cada jogo: 1 na temporada atual, 0,5 na anterior, 0,25 na retrasada, 0,125 na de 3 anos atrás
peso_jogo = PESO_ANTERIOR ** (TEMPORADA - historico["temporada"]).to_numpy()

clubes = sorted(set(historico["mandante"]) | set(historico["visitante"]))
idx_clube = {t: i for i, t in enumerate(clubes)}
hc = historico["mandante"].map(idx_clube).to_numpy()
hf = historico["visitante"].map(idx_clube).to_numpy()
hx = historico["gols_mandante"].to_numpy()
hy = historico["gols_visitante"].to_numpy()

# médias da liga ponderadas
media_casa = (peso_jogo * hx).sum() / peso_jogo.sum()
media_fora = (peso_jogo * hy).sum() / peso_jogo.sum()
media_liga = (media_casa + media_fora) / 2

# gols marcados, sofridos e "jogos" (todos ponderados) de cada clube, como mandante + visitante
N = len(clubes)
gols_pro = np.bincount(hc, peso_jogo * hx, N) + np.bincount(hf, peso_jogo * hy, N)
gols_contra = np.bincount(hc, peso_jogo * hy, N) + np.bincount(hf, peso_jogo * hx, N)
jogos_pond = np.bincount(hc, peso_jogo, N) + np.bincount(hf, peso_jogo, N)
# Encolhimento: cada time ganha JOGOS_FICTICIOS jogos fictícios com desempenho médio da liga (ataque = defesa = 1,00).
# Quem tem poucos jogos (promovidos sem histórico na Série A, como Remo e Chapecoense em 2026, que só têm os 34 jogos
# do ano) é puxado para a média; quem tem 60+ jogos equivalentes quase não muda. Backtest 2016-2026
# (experimentos/ajuste_encolhido.py e promovidos.py): log-placar +0,0064 ± 0,0017 em 10 de 11 temporadas, e
# +0,0172 ± 0,0081 nos jogos que envolvem um promovido. 0 = o atalho puro (gols ÷ jogos ÷ média da liga).
JOGOS_FICTICIOS = 10
ataque_todos = (gols_pro + JOGOS_FICTICIOS * media_liga) / ((jogos_pond + JOGOS_FICTICIOS) * media_liga)   # 1,2 = marca 20% mais que o time médio
defesa_todos = (gols_contra + JOGOS_FICTICIOS * media_liga) / ((jogos_pond + JOGOS_FICTICIOS) * media_liga)  # 0,8 = sofre 20% menos (defesa boa = número baixo)

# só os times da temporada atual seguem para a simulação
times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
T = len(times)
indice = {t: i for i, t in enumerate(times)}
ids = [idx_clube[t] for t in times]
ataque, defesa = ataque_todos[ids], defesa_todos[ids]

pd.DataFrame({"ataque": ataque, "defesa": defesa, "jogos_ponderados": jogos_pond[ids]},
             index=times).sort_values("ataque", ascending=False).round(6).to_csv(ARQ_MEDIAS)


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
rho_amostra = grade[np.argmax([log_verossimilhanca(r) for r in grade])]
# O rho usado na simulação NÃO é o estimado acima: com as forças calculadas dos mesmos jogos, o rho "dentro
# da amostra" sai ~ -0,10 e faz o modelo prever empates demais (28,7% previstos vs 26,5% reais). Re-estimado
# fora da amostra (cada jogo previsto só com jogos anteriores, 2013-2026), o rho ótimo é ~ +0,005, e usar
# rho = 0 melhorou o log-placar em +0,0040 ± 0,0013 por jogo, em 11 das 14 temporadas
# (experimentos/calibracao_empate.py). Por isso rho = 0 (Poisson independente).
RHO_USADO = 0.0
rho = RHO_USADO
print(f"rho usado: {rho:.3f} (0 = Poisson independente; estimativa dentro da amostra: {rho_amostra:.3f}, não usada)")

# parâmetros globais do modelo, para scripts que calculam um jogo isolado (grafico_proximo_jogo.py)
pd.DataFrame({"media_casa": [media_casa], "media_fora": [media_fora], "rho": [rho]}).to_csv(
    PASTA_DADOS / "parametros_modelo.csv", index=False)

# Diagnóstico: o modelo com rho prevê melhor os empates e os placares baixos?
P_ind = tabela_placares(lam_obs, mu_obs, 0.0)
P_dc = tabela_placares(lam_obs, mu_obs, rho_amostra)
print("\nFrequência nos jogos já realizados vs. o que cada modelo previa (diagnóstico dentro da amostra):")
print(f"{'':<12}{'real':>8}{'Poisson':>10}{'DC ρ amostra':>13}")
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

# As simulações rodam em lotes de TAMANHO_LOTE: a cada lote só se acumula a contagem de quantas
# vezes cada time terminou em cada posição (e a soma de pontos). Com um lote só (N <= TAMANHO_LOTE)
# o resultado é idêntico ao de rodar tudo de uma vez.
contagem = np.zeros((T, T), dtype=np.int64)   # contagem[time, posição] (posição 0 = campeão)
contagem_placares = np.zeros((J, n_placares * n_placares), dtype=np.int64)  # quantas vezes saiu cada placar em cada jogo
soma_pts = np.zeros(T)
feitas = 0
while feitas < N_SIMULACOES:
    n = min(TAMANHO_LOTE, N_SIMULACOES - feitas)

    gols_casa = np.empty((n, J), dtype=int)
    gols_fora = np.empty((n, J), dtype=int)
    for j in range(J):
        placar = rng.choice(P.shape[1], size=n, p=P[j])
        contagem_placares[j] += np.bincount(placar, minlength=n_placares * n_placares)
        gols_casa[:, j] = placar // n_placares  # linha da tabela = gols do mandante
        gols_fora[:, j] = placar % n_placares   # coluna da tabela = gols do visitante

    vit_casa = gols_casa > gols_fora
    vit_fora = gols_fora > gols_casa
    empate = gols_casa == gols_fora

    pts = base["pts"].to_numpy() + (3 * vit_casa + empate) @ M_casa + (3 * vit_fora + empate) @ M_fora
    vit = base["vit"].to_numpy() + vit_casa @ M_casa + vit_fora @ M_fora
    gp = base["gp"].to_numpy() + gols_casa @ M_casa + gols_fora @ M_fora
    gc = base["gc"].to_numpy() + gols_fora @ M_casa + gols_casa @ M_fora

    # Desempate: pontos, vitórias, saldo, gols pró (juntos em um único número para ordenar)
    chave = (pts.astype(np.int64) * 10**12 + vit.astype(np.int64) * 10**9
             + (gp - gc + 1000).astype(np.int64) * 10**4 + gp.astype(np.int64))
    ordem = np.argsort(-chave, axis=1)
    posicao = np.argsort(ordem, axis=1)

    for t in range(T):
        contagem[t] += np.bincount(posicao[:, t], minlength=T)
    soma_pts += pts.sum(axis=0)
    feitas += n
    if N_SIMULACOES > TAMANHO_LOTE:
        print(f"  {feitas:,} / {N_SIMULACOES:,} simulações")

# Distribuição completa: probabilidade de cada time terminar em cada posição (1º ao 20º).
# Usada por grafico_z4.py.
distribuicao = pd.DataFrame(contagem / N_SIMULACOES, index=times, columns=range(1, T + 1))
distribuicao.index.name = "time"
distribuicao.insert(0, "n_simulacoes", N_SIMULACOES)
distribuicao.round(6).to_csv(PASTA_DADOS / "distribuicao_posicoes.csv")

# Placares sorteados em cada jogo que falta (frequência nas N simulações). Usado por grafico_rodadas.py.
with open(PASTA_DADOS / "placares_simulados.csv", "w", newline="", encoding="utf-8") as f_ps:
    escritor = csv.writer(f_ps)
    escritor.writerow(["mandante", "visitante", "gols_mandante", "gols_visitante", "contagem", "prob"])
    for j, (m_, v_) in enumerate(restantes):
        for k in np.nonzero(contagem_placares[j])[0]:
            escritor.writerow([m_, v_, k // n_placares, k % n_placares, int(contagem_placares[j, k]),
                               round(contagem_placares[j, k] / N_SIMULACOES, 6)])

# Ficha desta rodada, mostrada na tela dos gráficos (quantas simulações, semente, até que jogo vão os dados).
(PASTA_DADOS / "metadados_modelo_principal.json").write_text(json.dumps({
    "gerado_em": dt.datetime.now().isoformat(timespec="seconds"),
    "n_simulacoes": N_SIMULACOES, "semente": SEMENTE, "tamanho_lote": TAMANHO_LOTE,
    "dados_ate": f"{pd.to_datetime(jogos['data'], format='%d/%m/%Y').max():%d/%m/%Y}",
    "jogos_realizados": len(jogos), "jogos_restantes": J, "rho": float(rho), "temporada": TEMPORADA,
    "temporadas_anteriores": TEMPORADAS_ANTERIORES, "peso_anterior": PESO_ANTERIOR,
    "jogos_complementados": [{"mandante": j["mandante"], "visitante": j["visitante"],
                              "gols_mandante": j["gols_mandante"], "gols_visitante": j["gols_visitante"],
                              "data": f"{j['data']:%d/%m/%Y}"} for j in complementados],
}, ensure_ascii=False, indent=2), encoding="utf-8")

# ----------------------------------------------------------------------
# 7. RESULTADOS
# ----------------------------------------------------------------------
resultado = pd.DataFrame({
    "pts_hoje": base["pts"].to_numpy(),
    "pts_final": soma_pts / N_SIMULACOES,
    "titulo": contagem[:, 0] / N_SIMULACOES,
    "g4": contagem[:, :4].sum(axis=1) / N_SIMULACOES,
    "g6": contagem[:, :6].sum(axis=1) / N_SIMULACOES,
    "z4": contagem[:, T - 4:].sum(axis=1) / N_SIMULACOES,
}, index=times).sort_values(["titulo", "pts_final"], ascending=False)

print(f"\nResultado de {N_SIMULACOES:,} simulações dos jogos que faltam (Dixon-Coles):\n")
print(resultado.to_string(formatters={
    "pts_final": "{:.1f}".format,
    **{c: "{:.1%}".format for c in ["titulo", "g4", "g6", "z4"]}}))
