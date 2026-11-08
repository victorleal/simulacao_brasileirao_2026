"""
Simulação de Monte Carlo do Brasileirão 2026 -- Dixon-Coles com ajuste completo
(máxima verossimilhança) e backtest comparando os modelos.

MODELO
    log(lambda) = h + a[mandante] + b[visitante]      (gols esperados do mandante)
    log(mu)     =     a[visitante] + b[mandante]      (gols esperados do visitante)
    a[t] = ataque do time t        b[t] = "fragilidade" da defesa do time t (maior = pior)
    h    = vantagem de jogar em casa
    placar ~ Poisson(lambda) x Poisson(mu), com a correção de Dixon-Coles (rho) nos
    placares 0x0, 0x1, 1x0 e 1x1.

AJUSTE
    Todos os parâmetros (a e b de cada time, h e rho) são estimados JUNTOS: os valores que
    tornam os placares realmente ocorridos o mais prováveis possível (máxima verossimilhança).
    A otimização é feita por BFGS, implementado aqui com numpy (sem scipy).

BACKTEST
    Para cada data a partir do 100º jogo, ajusta cada modelo só com os jogos ANTERIORES e mede
    quanta probabilidade ele deu ao que aconteceu nos jogos daquela data.

Como rodar:
    python experimentos/ajuste_mle_backtest.py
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
ARQ_FORCAS = PASTA_DADOS / "forcas_times_mle.csv"

N_SIMULACOES = 100_000
TAMANHO_LOTE = 250_000   # simulações por lote em simular(): a memória não cresce com N
SEMENTE = 42
MAX_GOLS = 10
JOGOS_MINIMOS_BACKTEST = 100
GRADE_RHO = np.linspace(-0.3, 0.3, 601)

fatorial = np.array([math.factorial(k) for k in range(MAX_GOLS + 1)], dtype=float)
ks = np.arange(MAX_GOLS + 1)


# ----------------------------------------------------------------------
# DISTRIBUIÇÃO DE PLACARES (Poisson + Dixon-Coles)
# ----------------------------------------------------------------------
def poisson_pmf(lam):
    lam = lam[:, None]
    return np.exp(-lam) * lam ** ks / fatorial


def tabela_placares(lam, mu, rho):
    """P[j, x, y] = probabilidade do jogo j terminar x a y (mandante x visitante)."""
    P = poisson_pmf(lam)[:, :, None] * poisson_pmf(mu)[:, None, :]
    P[:, 0, 0] *= 1 - lam * mu * rho
    P[:, 0, 1] *= 1 + lam * rho
    P[:, 1, 0] *= 1 + mu * rho
    P[:, 1, 1] *= 1 - rho
    return P / P.sum(axis=(1, 2), keepdims=True)


# ----------------------------------------------------------------------
# AJUSTE COMPLETO POR MÁXIMA VEROSSIMILHANÇA
# ----------------------------------------------------------------------
def neg_log_verossimilhanca(theta, T, c, f, x, y, ajustar_rho):
    """
    Devolve (-log-verossimilhança, gradiente) para o vetor de parâmetros
    theta = [a (T valores), b (T valores), h, rho].
    c, f = índices do mandante e do visitante de cada jogo; x, y = gols de cada um.
    """
    a, b, h, rho = theta[:T], theta[T:2 * T], theta[2 * T], theta[2 * T + 1]
    log_lam = h + a[c] + b[f]
    log_mu = a[f] + b[c]
    lam, mu = np.exp(log_lam), np.exp(log_mu)

    # fator tau de Dixon-Coles em cada jogo (1 para placares fora dos 4 corrigidos)
    m00, m01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
    m10, m11 = (x == 1) & (y == 0), (x == 1) & (y == 1)
    tau = np.ones(len(x))
    tau[m00] = 1 - lam[m00] * mu[m00] * rho
    tau[m01] = 1 + lam[m01] * rho
    tau[m10] = 1 + mu[m10] * rho
    tau[m11] = 1 - rho
    if np.any(tau <= 0):                 # rho inválido (probabilidade negativa)
        return np.inf, np.zeros_like(theta)

    # log-verossimilhança: Poisson (sem a constante log(x!), que não depende dos parâmetros)
    ll = np.log(tau).sum() + (x * log_lam - lam).sum() + (y * log_mu - mu).sum()

    # gradiente em relação a log(lambda) e log(mu) de cada jogo
    g_lam, g_mu = x - lam, y - mu
    g_lam[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
    g_mu[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
    g_lam[m01] += lam[m01] * rho / tau[m01]
    g_mu[m10] += mu[m10] * rho / tau[m10]

    g_rho = (-lam[m00] * mu[m00] / tau[m00]).sum() + (lam[m01] / tau[m01]).sum() \
        + (mu[m10] / tau[m10]).sum() + (-1 / tau[m11]).sum()

    grad = np.zeros_like(theta)
    grad[:T] = np.bincount(c, g_lam, T) + np.bincount(f, g_mu, T)       # a
    grad[T:2 * T] = np.bincount(f, g_lam, T) + np.bincount(c, g_mu, T)  # b
    grad[2 * T] = g_lam.sum()                                           # h
    grad[2 * T + 1] = g_rho if ajustar_rho else 0.0                     # rho
    return -ll, -grad


def bfgs(fun, theta, max_iter=500, tol=1e-6):
    """
    Minimiza fun(theta) -> (valor, gradiente) pelo método BFGS.
    A cada passo: anda na direção que mais reduz a função (corrigida por uma aproximação
    da curvatura, H) e encurta o passo até ele realmente reduzir a função.
    """
    valor, g = fun(theta)
    n = len(theta)
    H = np.eye(n)                        # aproximação do inverso da curvatura
    for _ in range(max_iter):
        if np.linalg.norm(g) < tol:
            return theta, True
        p = -H @ g
        if g @ p >= 0:                   # direção ruim: recomeça só com o gradiente
            H, p = np.eye(n), -g
        t = 1.0
        while True:                      # encurta o passo até a função diminuir o bastante
            novo = theta + t * p
            novo_valor, novo_g = fun(novo)
            if novo_valor <= valor + 1e-4 * t * (g @ p):
                break
            t *= 0.5
            if t < 1e-12:
                return theta, False
        s, yv = novo - theta, novo_g - g
        sy = s @ yv
        if sy > 1e-12:                   # atualização BFGS da curvatura
            r = 1.0 / sy
            I = np.eye(n)
            H = (I - r * np.outer(s, yv)) @ H @ (I - r * np.outer(yv, s)) + r * np.outer(s, s)
        theta, valor, g = novo, novo_valor, novo_g
    return theta, False


def ajustar_mle(T, c, f, x, y, ajustar_rho=True, theta0=None):
    """Ajusta o modelo completo. Devolve (a, b, h, rho, theta, convergiu)."""
    if theta0 is None:
        mc, mf = x.mean(), y.mean()      # começa com todos os times iguais
        theta0 = np.zeros(2 * T + 2)
        theta0[:T] = np.log(mf)
        theta0[2 * T] = np.log(mc / mf)
    theta, ok = bfgs(lambda th: neg_log_verossimilhanca(th, T, c, f, x, y, ajustar_rho), theta0)
    a, b, h, rho = theta[:T].copy(), theta[T:2 * T].copy(), theta[2 * T], theta[2 * T + 1]
    # a e b só são definidos a menos de uma constante (soma em a, subtrai em b): fixa mean(b) = 0
    desloc = b.mean()
    a, b = a + desloc, b - desloc
    return a, b, h, rho, theta, ok


def lambdas_mle(a, b, h, casa, fora):
    return np.exp(h + a[casa] + b[fora]), np.exp(a[fora] + b[casa])


# ----------------------------------------------------------------------
# AJUSTE PELO ATALHO (usado nos modelos de comparação do backtest)
# ----------------------------------------------------------------------
def ajustar_razao(T, c, f, x, y, com_rho):
    """
    Atalho usado até agora: ataque = gols marcados / média da liga, defesa = gols sofridos /
    média da liga (ignora quem foi o adversário). Com `com_rho`, estima rho em grade.
    """
    mc, mf = x.mean(), y.mean()
    media_liga = (mc + mf) / 2
    jogos = np.bincount(c, minlength=T) + np.bincount(f, minlength=T)
    pro = np.bincount(c, x, T) + np.bincount(f, y, T)
    contra = np.bincount(c, y, T) + np.bincount(f, x, T)
    ataque, defesa = pro / jogos / media_liga, contra / jogos / media_liga

    rho = 0.0
    if com_rho:
        lam, mu = ataque[c] * defesa[f] * mc, ataque[f] * defesa[c] * mf
        r = GRADE_RHO[:, None]
        tau = np.ones((len(GRADE_RHO), len(x)))
        m00, m01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
        m10, m11 = (x == 1) & (y == 0), (x == 1) & (y == 1)
        tau[:, m00] = 1 - r * (lam * mu)[m00]
        tau[:, m01] = 1 + r * lam[m01]
        tau[:, m10] = 1 + r * mu[m10]
        tau[:, m11] = 1 - r
        ll = np.where((tau > 0).all(axis=1), np.log(np.where(tau > 0, tau, 1)).sum(axis=1), -np.inf)
        rho = GRADE_RHO[np.argmax(ll)]
    return ataque, defesa, mc, mf, rho


# ----------------------------------------------------------------------
# DADOS
# ----------------------------------------------------------------------
def carregar_dados():
    bruto = pd.read_csv(URL_DADOS)
    j = bruto[(bruto["League"] == "Serie A") & (bruto["Season"] == TEMPORADA) & bruto["HG"].notna()]
    jogos = pd.DataFrame({
        "data": pd.to_datetime(j["Date"], format="%d/%m/%Y"),
        "mandante": j["Home"],
        "visitante": j["Away"],
        "gols_mandante": j["HG"].astype(int),
        "gols_visitante": j["AG"].astype(int),
    }).sort_values("data", kind="stable").reset_index(drop=True)
    jogos.to_csv(ARQ_DADOS, index=False)
    print(f"{len(jogos)} jogos realizados salvos em {ARQ_DADOS} "
          f"({jogos['data'].min():%d/%m/%Y} a {jogos['data'].max():%d/%m/%Y})")
    return jogos


# ----------------------------------------------------------------------
# BACKTEST
# ----------------------------------------------------------------------
def notas_do_jogo(P, x, y):
    """Notas de uma previsão P (tabela de placares) para o placar real (x, y)."""
    log_placar = np.log(P[min(x, MAX_GOLS), min(y, MAX_GOLS)])
    p = np.array([np.tril(P, -1).sum(), np.trace(P), np.triu(P, 1).sum()])  # vitória, empate, derrota
    real = 0 if x > y else 1 if x == y else 2
    log_resultado = np.log(p[real])
    # RPS: erro quadrático das probabilidades acumuladas (vitória, vitória+empate)
    obs = np.cumsum(np.eye(3)[real])[:2]
    rps = 0.5 * ((np.cumsum(p)[:2] - obs) ** 2).sum()
    return log_placar, log_resultado, rps


def backtest(jogos, T, c, f, x, y):
    modelos = ["Liga média (sem times)", "Poisson (atalho)", "Dixon-Coles (atalho)",
               "Poisson (MLE)", "Dixon-Coles (MLE)"]
    notas = {m: [] for m in modelos}
    datas = jogos["data"].to_numpy()
    theta_poisson = theta_dc = None  # reaproveita o ajuste anterior como ponto de partida

    for data in np.unique(datas[JOGOS_MINIMOS_BACKTEST:]):
        tr = np.where(datas < data)[0]           # jogos anteriores a esta data
        te = np.where(datas == data)[0]          # jogos desta data (a prever)
        if len(tr) < JOGOS_MINIMOS_BACKTEST:
            continue
        ct, ft, xt, yt = c[tr], f[tr], x[tr], y[tr]

        # 0. liga média: todo time igual, só o mando de campo
        mc, mf = xt.mean(), yt.mean()
        # 1 e 2. atalho (razão), sem e com rho
        at1, de1, mc1, mf1, _ = ajustar_razao(T, ct, ft, xt, yt, com_rho=False)
        at2, de2, mc2, mf2, rho2 = ajustar_razao(T, ct, ft, xt, yt, com_rho=True)
        # 3 e 4. MLE, sem e com rho
        a3, b3, h3, _, theta_poisson, _ = ajustar_mle(T, ct, ft, xt, yt, False, theta_poisson)
        a4, b4, h4, rho4, theta_dc, _ = ajustar_mle(T, ct, ft, xt, yt, True, theta_dc)

        for i in te:
            casa, fora = np.array([c[i]]), np.array([f[i]])
            previsoes = {
                modelos[0]: (np.array([mc]), np.array([mf]), 0.0),
                modelos[1]: (at1[casa] * de1[fora] * mc1, at1[fora] * de1[casa] * mf1, 0.0),
                modelos[2]: (at2[casa] * de2[fora] * mc2, at2[fora] * de2[casa] * mf2, rho2),
                modelos[3]: (*lambdas_mle(a3, b3, h3, casa, fora), 0.0),
                modelos[4]: (*lambdas_mle(a4, b4, h4, casa, fora), rho4),
            }
            for m, (lam, mu, rho) in previsoes.items():
                notas[m].append(notas_do_jogo(tabela_placares(lam, mu, rho)[0], x[i], y[i]))

    notas = {m: np.array(v) for m, v in notas.items()}
    n = len(notas[modelos[0]])
    print(f"\nBacktest em {n} jogos (cada data prevista só com os jogos anteriores):")
    print("log-score: log da probabilidade dada ao que aconteceu (maior = melhor)")
    print("RPS: erro das probabilidades de vitória/empate/derrota (menor = melhor)")
    print("Diferença vs. 'Poisson (atalho)' em log-score do placar, com erro padrão:\n")
    print(f"{'modelo':<26}{'log-placar':>11}{'log-result.':>12}{'RPS':>8}{'dif. placar (±EP)':>22}")
    ref = notas[modelos[1]][:, 0]
    for m in modelos:
        v = notas[m]
        d = v[:, 0] - ref
        dif = "-" if m == modelos[1] else f"{d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(n):.4f}"
        print(f"{m:<26}{v[:, 0].mean():>11.4f}{v[:, 1].mean():>12.4f}{v[:, 2].mean():>8.4f}{dif:>22}")


# ----------------------------------------------------------------------
# MONTE CARLO
# ----------------------------------------------------------------------
def simular(jogos, times, indice, a, b, h, rho, imprimir=True):
    T = len(times)
    ja_jogados = set(zip(jogos["mandante"], jogos["visitante"]))
    restantes = [(p, q) for p, q in itertools.permutations(times, 2) if (p, q) not in ja_jogados]
    J = len(restantes)
    if imprimir:
        print(f"Jogos que faltam: {J}")

    casa = np.array([indice[p] for p, _ in restantes])
    fora = np.array([indice[q] for _, q in restantes])
    lam_casa, lam_fora = lambdas_mle(a, b, h, casa, fora)

    rng = np.random.default_rng(SEMENTE)
    P = tabela_placares(lam_casa, lam_fora, rho).reshape(J, -1)
    M_casa, M_fora = np.eye(T)[casa], np.eye(T)[fora]

    base = pd.DataFrame(0, index=times, columns=["pts", "vit", "gp", "gc"])
    for _, j in jogos.iterrows():
        for time, pro, contra in ((j["mandante"], j["gols_mandante"], j["gols_visitante"]),
                                  (j["visitante"], j["gols_visitante"], j["gols_mandante"])):
            base.loc[time, "gp"] += pro
            base.loc[time, "gc"] += contra
            base.loc[time, "pts"] += 3 if pro > contra else (1 if pro == contra else 0)
            base.loc[time, "vit"] += pro > contra

    # simulações em lotes: acumula só quantas vezes cada time terminou em cada posição
    contagem = np.zeros((T, T), dtype=np.int64)    # contagem[time, posição] (posição 0 = campeão)
    soma_pts = np.zeros(T)
    feitas = 0
    while feitas < N_SIMULACOES:
        n = min(TAMANHO_LOTE, N_SIMULACOES - feitas)
        gols_casa = np.empty((n, J), dtype=int)
        gols_fora = np.empty((n, J), dtype=int)
        for j in range(J):
            placar = rng.choice(P.shape[1], size=n, p=P[j])
            gols_casa[:, j] = placar // (MAX_GOLS + 1)
            gols_fora[:, j] = placar % (MAX_GOLS + 1)
        vit_casa, vit_fora = gols_casa > gols_fora, gols_fora > gols_casa
        empate = gols_casa == gols_fora

        pts = base["pts"].to_numpy() + (3 * vit_casa + empate) @ M_casa + (3 * vit_fora + empate) @ M_fora
        vit = base["vit"].to_numpy() + vit_casa @ M_casa + vit_fora @ M_fora
        gp = base["gp"].to_numpy() + gols_casa @ M_casa + gols_fora @ M_fora
        gc = base["gc"].to_numpy() + gols_fora @ M_casa + gols_casa @ M_fora

        # Desempate: pontos, vitórias, saldo, gols pró (juntos em um número para ordenar)
        chave = (pts.astype(np.int64) * 10**12 + vit.astype(np.int64) * 10**9
                 + (gp - gc + 1000).astype(np.int64) * 10**4 + gp.astype(np.int64))
        posicao = np.argsort(np.argsort(-chave, axis=1), axis=1)  # 0 = campeão
        for t in range(T):
            contagem[t] += np.bincount(posicao[:, t], minlength=T)
        soma_pts += pts.sum(axis=0)
        feitas += n

    resultado = pd.DataFrame({
        "pts_hoje": base["pts"].to_numpy(),
        "pts_final": soma_pts / N_SIMULACOES,
        "titulo": contagem[:, 0] / N_SIMULACOES,
        "g4": contagem[:, :4].sum(axis=1) / N_SIMULACOES,
        "g6": contagem[:, :6].sum(axis=1) / N_SIMULACOES,
        "z4": contagem[:, T - 4:].sum(axis=1) / N_SIMULACOES,
    }, index=times).sort_values(["titulo", "pts_final"], ascending=False)
    # probabilidade de cada time terminar em cada posição (1º ao último); guardada à parte
    # para não poluir a tabela impressa. Usada por intervalo_confianca.py e pelos gráficos.
    resultado.attrs["distribuicao"] = pd.DataFrame(contagem / N_SIMULACOES, index=times, columns=range(1, T + 1))
    if imprimir:
        print(f"\nResultado de {N_SIMULACOES:,} simulações (Dixon-Coles, ajuste por máxima verossimilhança):\n")
        print(resultado.to_string(formatters={
            "pts_final": "{:.1f}".format,
            **{k: "{:.1%}".format for k in ["titulo", "g4", "g6", "z4"]}}))
    return resultado


# ----------------------------------------------------------------------
def main():
    jogos = carregar_dados()
    times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
    T = len(times)
    indice = {t: i for i, t in enumerate(times)}
    c = jogos["mandante"].map(indice).to_numpy()
    f = jogos["visitante"].map(indice).to_numpy()
    x, y = jogos["gols_mandante"].to_numpy(), jogos["gols_visitante"].to_numpy()

    a, b, h, rho, _, ok = ajustar_mle(T, c, f, x, y)
    print(f"\nAjuste completo (todos os jogos): convergiu={ok}, h={h:.3f} "
          f"(mando multiplica os gols por {math.exp(h):.2f}), rho={rho:.3f}")
    forcas = pd.DataFrame({"ataque": np.exp(a), "defesa": np.exp(b)}, index=times)
    forcas.sort_values("ataque", ascending=False).round(3).to_csv(ARQ_FORCAS)
    print(f"Forças salvas em {ARQ_FORCAS} (ataque = gols esperados contra defesa média, "
          f"como visitante; defesa > 1 = defesa fraca)")

    backtest(jogos, T, c, f, x, y)
    print()
    simular(jogos, times, indice, a, b, h, rho)


if __name__ == "__main__":
    main()
