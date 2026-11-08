"""
Teste: jogar outras competições afeta o desempenho no Brasileirão?

Variáveis de cada time em cada jogo do Brasileirão (calculadas no horário do jogo, em UTC,
usando Brasileirão + Libertadores, Sul-Americana, Recopa, Copa do Brasil e Supercopa;
estaduais NÃO entram):
    descanso     dias desde o último jogo em qualquer competição (máx. 7), menos 4
    jogos_14d    jogos em qualquer competição nos 14 dias anteriores, menos 3
    ativo        1 se o time ainda tem jogo de Libertadores/Sul-Americana/Copa do Brasil pela frente
    eliminado    1 se saiu dessas competições (não está mais "ativo") há até 30 dias

Modelo (ajuste completo por máxima verossimilhança, como em ajuste_mle_backtest.py):
    log(lambda_mandante)  = h + a[mandante] + b[visitante] + z_mandante . gama + z_visitante . delta
    log(lambda_visitante) =     a[visitante] + b[mandante] + z_visitante . gama + z_mandante . delta
    gama  = efeito da variável do PRÓPRIO time sobre os gols que ele faz
    delta = efeito da variável do ADVERSÁRIO sobre os gols que o time faz
            (ex.: adversário cansado -> o time faz mais gols)

Dois testes:
    1. Razão de verossimilhança, com os 338 jogos (a variável melhora o ajuste além do acaso?)
    2. Backtest: prever cada data só com jogos anteriores (a variável melhora a previsão?)

Limitação: os jogos estaduais (jan-abr) ficam de fora, então descanso e jogos_14d estão
superestimados/subestimados nesse período. Por isso o teste 1 é repetido só com jogos a partir
de 01/05 (as variáveis valem 0 antes disso).

Como rodar:
    python experimentos/competicoes_paralelas.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

import ajuste_mle_backtest as m

PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"
ARQ_OUTRAS = PASTA_DADOS / "outras_competicoes_2026.csv"
COMPETICOES_ATIVAS = ["libertadores", "sudamericana", "copa_do_brasil"]
VARIAVEIS = ["descanso", "jogos_14d", "ativo", "eliminado"]
CORTE_ESTADUAIS = pd.Timestamp("2026-05-01")


# ----------------------------------------------------------------------
# DADOS E VARIÁVEIS
# ----------------------------------------------------------------------
def carregar():
    """Jogos do Brasileirão com horário (UTC) e jogos das outras competições, sem estaduais."""
    bruto = pd.read_csv(m.URL_DADOS)
    j = bruto[(bruto["League"] == "Serie A") & (bruto["Season"] == m.TEMPORADA) & bruto["HG"].notna()]
    jogos = pd.DataFrame({
        "data": pd.to_datetime(j["Date"] + " " + j["Time"], format="%d/%m/%Y %H:%M"),
        "mandante": j["Home"], "visitante": j["Away"],
        "gols_mandante": j["HG"].astype(int), "gols_visitante": j["AG"].astype(int),
    }).sort_values("data", kind="stable").reset_index(drop=True)

    outras = pd.read_csv(ARQ_OUTRAS)
    outras = outras[~outras["competicao"].str.startswith("estadual")].copy()
    outras["data"] = pd.to_datetime(outras["data_utc"]).dt.tz_localize(None)
    return jogos, outras


def montar_variaveis(jogos, outras):
    """Devolve (ZH, ZA): variáveis do mandante e do visitante em cada jogo (n_jogos x 4)."""
    # agenda de cada time: todos os horários de jogo e os de competições "ativas"
    agenda, paralelas = {}, {}
    for _, r in jogos.iterrows():
        for t in (r["mandante"], r["visitante"]):
            agenda.setdefault(t, []).append(r["data"])
    for _, r in outras.iterrows():
        for t in (r["mandante"], r["visitante"]):
            agenda.setdefault(t, []).append(r["data"])
            if r["competicao"] in COMPETICOES_ATIVAS:
                paralelas.setdefault(t, []).append(r["data"])
    agenda = {t: np.sort(np.array(v, dtype="datetime64[ns]")) for t, v in agenda.items()}
    paralelas = {t: np.sort(np.array(v, dtype="datetime64[ns]")) for t, v in paralelas.items()}

    def variaveis(time, t):
        t = np.datetime64(t)
        ag = agenda[time]
        antes = ag[ag < t]
        dias = (t - antes[-1]) / np.timedelta64(1, "D") if len(antes) else 7.0
        n14 = int(((ag < t) & (ag >= t - np.timedelta64(14, "D"))).sum())
        par = paralelas.get(time, np.array([], dtype="datetime64[ns]"))
        ativo = bool((par > t).any())
        ultimo = par[par < t]
        elim = (not ativo) and len(ultimo) > 0 and (t - ultimo[-1]) <= np.timedelta64(30, "D")
        return [min(dias, 7.0) - 4.0, n14 - 3.0, float(ativo), float(elim)]

    ZH = np.array([variaveis(r["mandante"], r["data"]) for _, r in jogos.iterrows()])
    ZA = np.array([variaveis(r["visitante"], r["data"]) for _, r in jogos.iterrows()])
    return ZH, ZA


# ----------------------------------------------------------------------
# MODELO COM VARIÁVEIS
# ----------------------------------------------------------------------
def indices(T, K):
    """Posição de cada grupo de parâmetros em theta = [a, b, h, rho, gama, delta]."""
    return slice(0, T), slice(T, 2 * T), 2 * T, 2 * T + 1, slice(2 * T + 2, 2 * T + 2 + K), \
        slice(2 * T + 2 + K, 2 * T + 2 + 2 * K)


def neg_log_verossimilhanca(theta, T, K, c, f, x, y, ZH, ZA):
    """(-log-verossimilhança, gradiente). Igual a ajuste_mle_backtest.py, com os termos gama/delta."""
    ia, ib, ih, irho, ig, idl = indices(T, K)
    a, b, h, rho, gama, delta = theta[ia], theta[ib], theta[ih], theta[irho], theta[ig], theta[idl]
    log_lam = h + a[c] + b[f] + ZH @ gama + ZA @ delta
    log_mu = a[f] + b[c] + ZA @ gama + ZH @ delta
    with np.errstate(over="ignore", invalid="ignore"):  # passos extremos do otimizador: rejeitados abaixo
        lam, mu = np.exp(log_lam), np.exp(log_mu)

    m00, m01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
    m10, m11 = (x == 1) & (y == 0), (x == 1) & (y == 1)
    tau = np.ones(len(x))
    with np.errstate(over="ignore", invalid="ignore"):
        tau[m00] = 1 - lam[m00] * mu[m00] * rho
    tau[m01] = 1 + lam[m01] * rho
    tau[m10] = 1 + mu[m10] * rho
    tau[m11] = 1 - rho
    if np.any(tau <= 0):
        return np.inf, np.zeros_like(theta)

    ll = np.log(tau).sum() + (x * log_lam - lam).sum() + (y * log_mu - mu).sum()

    g_lam, g_mu = x - lam, y - mu
    g_lam[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
    g_mu[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
    g_lam[m01] += lam[m01] * rho / tau[m01]
    g_mu[m10] += mu[m10] * rho / tau[m10]
    g_rho = (-lam[m00] * mu[m00] / tau[m00]).sum() + (lam[m01] / tau[m01]).sum() \
        + (mu[m10] / tau[m10]).sum() + (-1 / tau[m11]).sum()

    grad = np.zeros_like(theta)
    grad[ia] = np.bincount(c, g_lam, T) + np.bincount(f, g_mu, T)
    grad[ib] = np.bincount(f, g_lam, T) + np.bincount(c, g_mu, T)
    grad[ih] = g_lam.sum()
    grad[irho] = g_rho
    if K:
        grad[ig] = ZH.T @ g_lam + ZA.T @ g_mu
        grad[idl] = ZA.T @ g_lam + ZH.T @ g_mu
    return -ll, -grad


def ajustar(T, c, f, x, y, ZH, ZA, theta0=None):
    """Ajusta o modelo. K (nº de variáveis) vem do formato de ZH. Devolve (theta, log-verossimilhança)."""
    K = ZH.shape[1]
    if theta0 is None:
        mc, mf = x.mean(), y.mean()
        theta0 = np.zeros(2 * T + 2 + 2 * K)
        theta0[:T] = np.log(mf)
        theta0[2 * T] = np.log(mc / mf)
    fun = lambda th: neg_log_verossimilhanca(th, T, K, c, f, x, y, ZH, ZA)
    theta, _ = m.bfgs(fun, theta0)
    return theta, -fun(theta)[0], fun


def lambdas(theta, T, K, c, f, ZH, ZA):
    ia, ib, ih, _, ig, idl = indices(T, K)
    return (np.exp(theta[ih] + theta[ia][c] + theta[ib][f] + ZH @ theta[ig] + ZA @ theta[idl]),
            np.exp(theta[ia][f] + theta[ib][c] + ZA @ theta[ig] + ZH @ theta[idl]))


def hessiana(fun, theta, eps=1e-4):
    """Hessiana numérica (diferenças finitas do gradiente analítico)."""
    n = len(theta)
    H = np.zeros((n, n))
    for k in range(n):
        e = np.zeros(n)
        e[k] = eps
        H[:, k] = (fun(theta + e)[1] - fun(theta - e)[1]) / (2 * eps)
    return (H + H.T) / 2


def p_valor_qui2(x, gl):
    """P(qui-quadrado com gl graus de liberdade >= x), para gl par."""
    return math.exp(-x / 2) * sum((x / 2) ** k / math.factorial(k) for k in range(gl // 2))


# ----------------------------------------------------------------------
# TESTE 1: RAZÃO DE VEROSSIMILHANÇA
# ----------------------------------------------------------------------
def teste_verossimilhanca(T, c, f, x, y, ZH, ZA, jogos):
    ZH_sem, ZA_sem = ZH[:, :0], ZA[:, :0]
    _, ll0, _ = ajustar(T, c, f, x, y, ZH_sem, ZA_sem)
    depois = (jogos["data"] >= CORTE_ESTADUAIS).to_numpy()[:, None]   # variáveis só valem a partir de 01/05
    ZH_tarde, ZA_tarde = ZH * depois, ZA * depois

    print(f"\nTESTE 1 - razão de verossimilhança ({len(x)} jogos)")
    print("Efeito sobre os gols esperados de cada time, por unidade da variável "
          "(descanso: 1 dia; jogos_14d: 1 jogo; ativo/eliminado: sim vs. não).")
    print("gama = variável do próprio time | delta = variável do adversário | ± = erro padrão\n")
    print(f"{'variável':<12}{'gama (próprio)':>20}{'delta (adversário)':>22}{'p-valor':>10}{'p (>=01/05)':>13}")

    for k, nome in enumerate(VARIAVEIS):
        resultados = []
        for zh, za in ((ZH[:, [k]], ZA[:, [k]]), (ZH_tarde[:, [k]], ZA_tarde[:, [k]])):
            theta, ll, fun = ajustar(T, c, f, x, y, zh, za)
            resultados.append((theta, ll, fun, 2 * (ll - ll0)))
        theta, ll, fun, lr = resultados[0]
        ia, ib, ih, irho, ig, idl = indices(T, 1)
        variancias = np.diag(np.linalg.pinv(hessiana(fun, theta)))  # só gama e delta importam aqui
        g, d = theta[ig][0], theta[idl][0]
        sg, sd = math.sqrt(variancias[ig][0]), math.sqrt(variancias[idl][0])
        print(f"{nome:<12}{f'{math.exp(g) - 1:+.1%} (±{sg:.2f})':>20}{f'{math.exp(d) - 1:+.1%} (±{sd:.2f})':>22}"
              f"{p_valor_qui2(lr, 2):>10.3f}{p_valor_qui2(resultados[1][3], 2):>13.3f}")

    theta, ll, fun = ajustar(T, c, f, x, y, ZH, ZA)[:3]
    lr = 2 * (ll - ll0)
    print(f"{'todas juntas':<12}{'':>42}{p_valor_qui2(lr, 2 * len(VARIAVEIS)):>10.3f}")


# ----------------------------------------------------------------------
# TESTE 2: BACKTEST
# ----------------------------------------------------------------------
def backtest(T, c, f, x, y, ZH, ZA, jogos):
    modelos = {"sem variáveis (MLE)": []}
    modelos.update({f"+ {v}": [i] for i, v in enumerate(VARIAVEIS)})
    modelos["+ todas"] = list(range(len(VARIAVEIS)))

    notas = {nome: [] for nome in modelos}
    notas["Dixon-Coles (atalho)"] = []
    thetas = {nome: None for nome in modelos}
    datas = jogos["data"].dt.normalize().to_numpy()

    for data in np.unique(datas[m.JOGOS_MINIMOS_BACKTEST:]):
        tr = np.where(datas < data)[0]
        te = np.where(datas == data)[0]
        if len(tr) < m.JOGOS_MINIMOS_BACKTEST:
            continue

        for nome, cols in modelos.items():
            theta, _, _ = ajustar(T, c[tr], f[tr], x[tr], y[tr], ZH[tr][:, cols], ZA[tr][:, cols], thetas[nome])
            thetas[nome] = theta
            lam, mu = lambdas(theta, T, len(cols), c[te], f[te], ZH[te][:, cols], ZA[te][:, cols])
            rho = theta[2 * T + 1]
            for j, i in enumerate(te):
                P = m.tabela_placares(lam[j:j + 1], mu[j:j + 1], rho)[0]
                notas[nome].append(m.notas_do_jogo(P, x[i], y[i]))

        at, de, mc, mf, rho = m.ajustar_razao(T, c[tr], f[tr], x[tr], y[tr], com_rho=True)
        for i in te:
            P = m.tabela_placares(np.array([at[c[i]] * de[f[i]] * mc]),
                                  np.array([at[f[i]] * de[c[i]] * mf]), rho)[0]
            notas["Dixon-Coles (atalho)"].append(m.notas_do_jogo(P, x[i], y[i]))

    notas = {k: np.array(v) for k, v in notas.items()}
    ref = notas["sem variáveis (MLE)"]
    n = len(ref)
    print(f"\nTESTE 2 - backtest em {n} jogos (cada data prevista só com os jogos anteriores)")
    print("Diferença vs. 'sem variáveis (MLE)' em log-score do placar e RPS, com erro padrão "
          "(log-score: maior = melhor; RPS: menor = melhor)\n")
    print(f"{'modelo':<24}{'log-placar':>11}{'RPS':>8}{'dif. log-placar':>20}{'dif. RPS':>20}")
    for nome, v in notas.items():
        if nome == "sem variáveis (MLE)":
            d1 = d2 = "-"
        else:
            a_, b_ = v[:, 0] - ref[:, 0], v[:, 2] - ref[:, 2]
            d1 = f"{a_.mean():+.4f} ± {a_.std(ddof=1) / np.sqrt(n):.4f}"
            d2 = f"{b_.mean():+.4f} ± {b_.std(ddof=1) / np.sqrt(n):.4f}"
        print(f"{nome:<24}{v[:, 0].mean():>11.4f}{v[:, 2].mean():>8.4f}{d1:>20}{d2:>20}")


# ----------------------------------------------------------------------
def main():
    jogos, outras = carregar()
    times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
    T = len(times)
    indice = {t: i for i, t in enumerate(times)}
    c = jogos["mandante"].map(indice).to_numpy()
    f = jogos["visitante"].map(indice).to_numpy()
    x, y = jogos["gols_mandante"].to_numpy(), jogos["gols_visitante"].to_numpy()
    print(f"{len(jogos)} jogos do Brasileirão e {len(outras)} jogos de outras competições (sem estaduais)")

    ZH, ZA = montar_variaveis(jogos, outras)
    Z = np.vstack([ZH, ZA])
    print("\nVariáveis (média e intervalo, sobre os jogos-time do Brasileirão):")
    for k, nome in enumerate(VARIAVEIS):
        print(f"  {nome:<10} média {Z[:, k].mean():+.2f}  (mín {Z[:, k].min():+.0f}, máx {Z[:, k].max():+.0f})")

    teste_verossimilhanca(T, c, f, x, y, ZH, ZA, jogos)
    backtest(T, c, f, x, y, ZH, ZA, jogos)


if __name__ == "__main__":
    main()
