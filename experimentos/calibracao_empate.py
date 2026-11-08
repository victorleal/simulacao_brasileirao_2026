"""
Calibração do empate: o modelo empata demais? Se sim, ajustar muda o Z4?

O modelo final (Poisson + Dixon-Coles, rho fixo ~ -0,10) prevê ~28-29% de empates; nos jogos reais
saem uns 26-27%. Este script (1) mede isso, (2) testa dois ajustes e (3) mostra quanto o Z4 muda.

BASE   igual ao modelo final: forças pelo atalho (temporada atual peso 1 + 3 anteriores com 0,5^k),
       calculadas só com jogos anteriores (walk-forward, reaproveita moral_do_time.passo1_base).

AJUSTES (cada um é re-estimado a cada data só com jogos ANTERIORES, por máxima verossimilhança do
placar observado, usando as forças fora da amostra como base):
  Teste 1  rho do Dixon-Coles re-estimado (em vez de fixo em -0,105). Variantes: rho = 0 (Poisson
           puro) e rho por máxima verossimilhança.
  Teste 2  fator de empate k: multiplica a probabilidade de todos os empates (0x0, 1x1, 2x2, ...)
           por k e renormaliza. k < 1 = menos empates. Variantes: só k (rho fixo) e k + rho juntos.

Variantes avaliadas:
  V0 atual (rho = -0,105, k = 1)   V1 rho = 0   V2 rho estimado   V3 k estimado (rho = -0,105)
  V4 rho e k estimados juntos

Avaliação: jogos a partir do 100º de cada temporada, 2013-2026 (mesmo corte dos outros backtests);
log-score do placar e do resultado, RPS, diferença pareada vs. V0 com erro padrão.

Parte final: a simulação de 2026 (1.000.000 por variante, mesma semente e mesmos números aleatórios
em todas as variantes, para a diferença entre elas não vir do sorteio) e o Z4 de cada variante.

Como rodar:
    python experimentos/calibracao_empate.py                      # 1.000.000 simulações por variante
    python experimentos/calibracao_empate.py --simulacoes 200000
"""

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import ajuste_mle_backtest as m        # noqa: E402
import moral_do_time as mt             # noqa: E402
import complemento_espn                # noqa: E402

RHO_FIXO = -0.105
GRADE_RHO = np.round(np.arange(-0.30, 0.1001, 0.005), 3)     # inclui -0,105
GRADE_K = np.linspace(0.80, 1.10, 25)
MAX = m.MAX_GOLS
VARIANTES = ["V0 atual", "V1 rho=0", "V2 rho est.", "V3 k est.", "V4 rho+k est."]
FOCO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]
SEMENTE = 42
LOTE = 250_000


def argumento(nome, padrao):
    return type(padrao)(sys.argv[sys.argv.index(nome) + 1]) if nome in sys.argv else padrao


# ----------------------------------------------------------------------
# Verossimilhança do placar em função de (rho, k), acumulada no tempo
# ----------------------------------------------------------------------
def acumulados(lam, mu, x, y, treinavel):
    """
    Para cada jogo, log da probabilidade do placar real para cada rho da grade e, para cada (k, rho),
    o termo extra do fator de empate. Somados em ordem cronológica: C[:, i] = soma dos jogos
    treináveis de índice < i  (os jogos estão ordenados por data).
        p(placar | rho, k) = k^[empate] * tau * Pind / Z(rho)  /  (1 + (k-1) * d(rho)),
        d(rho) = probabilidade de empate da tabela com rho.
    """
    n = len(x)
    Pind = m.poisson_pmf(lam)[:, :, None] * m.poisson_pmf(mu)[:, None, :]
    xt, yt = np.minimum(x, MAX), np.minimum(y, MAX)
    pact = Pind[np.arange(n), xt, yt]
    S = Pind.sum(axis=(1, 2))
    Dind = np.trace(Pind, axis1=1, axis2=2)
    p00, p01, p10, p11 = Pind[:, 0, 0], Pind[:, 0, 1], Pind[:, 1, 0], Pind[:, 1, 1]
    R = GRADE_RHO[None, :]
    L, M = lam[:, None], mu[:, None]
    t00, t01, t10 = 1 - L * M * R, 1 + L * R, 1 + M * R
    t11 = np.broadcast_to(1 - R, t00.shape)
    valido = (t00 > 0) & (t01 > 0) & (t10 > 0) & (t11 > 0)
    tau = np.ones_like(t00)
    for cel, t in (((xt == 0) & (yt == 0), t00), ((xt == 0) & (yt == 1), t01),
                   ((xt == 1) & (yt == 0), t10), ((xt == 1) & (yt == 1), t11)):
        tau = np.where(cel[:, None], t, tau)
    Z = (S[:, None] + (t00 - 1) * p00[:, None] + (t01 - 1) * p01[:, None]
         + (t10 - 1) * p10[:, None] + (t11 - 1) * p11[:, None])
    D = Dind[:, None] + (t00 - 1) * p00[:, None] + (t11 - 1) * p11[:, None]
    Zs = np.where(valido, Z, 1.0)
    logp = np.where(valido, np.log(pact)[:, None] + np.log(np.where(valido, tau, 1.0)) - np.log(Zs), -1e9)
    d = np.where(valido, D / Zs, 0.0)
    w = treinavel.astype(float)[:, None]
    zero = np.zeros((1, len(GRADE_RHO)))
    C_rho = np.vstack([zero, np.cumsum(logp * w, axis=0)])
    C_emp = np.concatenate([[0.0], np.cumsum(treinavel * (xt == yt))])
    C_k = np.empty((len(GRADE_K), n + 1, len(GRADE_RHO)))
    for a, k in enumerate(GRADE_K):
        C_k[a] = np.vstack([zero, np.cumsum(np.log1p((k - 1) * d) * w, axis=0)])
    return C_rho, C_emp, C_k


def escolher(acum, corte, rho_fixo=None, usar_k=False):
    """(rho, k) de máxima verossimilhança com os jogos treináveis de índice < corte."""
    C_rho, C_emp, C_k = acum
    if not usar_k:
        return GRADE_RHO[np.argmax(C_rho[corte])], 1.0
    LL = C_rho[corte][None, :] + C_emp[corte] * np.log(GRADE_K)[:, None] - C_k[:, corte, :]
    if rho_fixo is not None:
        LL = np.where(np.isclose(GRADE_RHO, rho_fixo)[None, :], LL, -np.inf)
    a, r = np.unravel_index(np.argmax(LL), LL.shape)
    return GRADE_RHO[r], GRADE_K[a]


def tabela(lam, mu, rho, k):
    P = m.tabela_placares(lam, mu, rho)
    if k != 1.0:
        i = np.arange(MAX + 1)
        P[:, i, i] *= k
        P /= P.sum(axis=(1, 2), keepdims=True)
    return P


def parametros_da_variante(v, acum, corte):
    if v == 0:
        return RHO_FIXO, 1.0
    if v == 1:
        return 0.0, 1.0
    if v == 2:
        return escolher(acum, corte)
    if v == 3:
        return escolher(acum, corte, rho_fixo=RHO_FIXO, usar_k=True)
    return escolher(acum, corte, usar_k=True)


# ----------------------------------------------------------------------
# Simulação de 2026 com tabela de placares própria de cada variante
# ----------------------------------------------------------------------
def simular_2026(P_flat, casa, fora, base, T, n_sim, semente=SEMENTE):
    """contagem[time, posição] com N simulações; números aleatórios iguais em qualquer variante (mesma semente)."""
    J, ncel = P_flat.shape
    cdf = np.cumsum(P_flat, axis=1)
    rng = np.random.default_rng(semente)
    Mc, Mf = np.eye(T)[casa], np.eye(T)[fora]
    contagem = np.zeros((T, T), dtype=np.int64)
    empates = 0
    feitas = 0
    while feitas < n_sim:
        n = min(LOTE, n_sim - feitas)
        gc_ = np.empty((n, J), dtype=int)
        gf_ = np.empty((n, J), dtype=int)
        for j in range(J):
            placar = np.minimum(np.searchsorted(cdf[j], rng.random(n)), ncel - 1)
            gc_[:, j], gf_[:, j] = placar // (MAX + 1), placar % (MAX + 1)
        vc, vf, emp = gc_ > gf_, gf_ > gc_, gc_ == gf_
        empates += emp.sum()
        pts = base["pts"] + (3 * vc + emp) @ Mc + (3 * vf + emp) @ Mf
        vit = base["vit"] + vc @ Mc + vf @ Mf
        gp = base["gp"] + gc_ @ Mc + gf_ @ Mf
        gcon = base["gc"] + gf_ @ Mc + gc_ @ Mf
        chave = (pts.astype(np.int64) * 10**12 + vit.astype(np.int64) * 10**9
                 + (gp - gcon + 1000).astype(np.int64) * 10**4 + gp.astype(np.int64))
        posicao = np.argsort(np.argsort(-chave, axis=1), axis=1)
        for t in range(T):
            contagem[t] += np.bincount(posicao[:, t], minlength=T)
        feitas += n
    return contagem, empates / (n_sim * J)


def main():
    n_sim = argumento("--simulacoes", 1_000_000)
    df = mt.carregar()
    # resultado já encerrado que o football-data ainda não tem (ver complemento_espn.py)
    t26 = df[df["temporada"] == 2026]
    pares = set(zip(t26["mandante"], t26["visitante"]))
    extra = complemento_espn.jogos_faltantes(pares)
    if extra:
        df = pd.concat([df, pd.DataFrame({
            "temporada": 2026,
            "data": [pd.Timestamp(f"{j['data']:%Y-%m-%d}") for j in extra],
            "mandante": [j["mandante"] for j in extra], "visitante": [j["visitante"] for j in extra],
            "gols_mandante": [j["gols_mandante"] for j in extra],
            "gols_visitante": [j["gols_visitante"] for j in extra],
            "oddH": np.nan, "oddD": np.nan, "oddA": np.nan})], ignore_index=True)
        df = df.sort_values(["temporada", "data"], kind="stable").reset_index(drop=True)

    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    T_all = len(clubes)
    indice = {t: i for i, t in enumerate(clubes)}
    c = df["mandante"].map(indice).to_numpy()
    f = df["visitante"].map(indice).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    temporada, data = df["temporada"].to_numpy(), df["data"].to_numpy()
    n = len(df)

    lam, mu, pos = mt.passo1_base(df, T_all, c, f, x, y)
    treinavel = pos >= mt.MIN_JOGOS_AVALIAR
    avaliar = treinavel & (temporada >= mt.PRIMEIRA_AVALIADA)
    acum = acumulados(lam, mu, x, y, treinavel)

    # --------------------------- backtest walk-forward ---------------------------
    notas = [[] for _ in VARIANTES]
    prev = [[] for _ in VARIANTES]                      # P(vitória), P(empate), P(derrota)
    linhas, params = [], [[] for _ in VARIANTES]
    for s in range(mt.PRIMEIRA_AVALIADA, temporada.max() + 1):
        idx_s = np.where((temporada == s) & avaliar)[0]
        for d in np.unique(data[idx_s]):
            te = idx_s[data[idx_s] == d]
            for v in range(len(VARIANTES)):
                rho, k = parametros_da_variante(v, acum, te[0])
                P = tabela(lam[te], mu[te], rho, k)
                notas[v].append(np.array([m.notas_do_jogo(P[j], x[te][j], y[te][j]) for j in range(len(te))]))
                prev[v].append(np.stack([np.tril(P, -1).sum(axis=(1, 2)), np.trace(P, axis1=1, axis2=2),
                                         np.triu(P, 1).sum(axis=(1, 2))], axis=1))
                params[v].append((s, rho, k))
            linhas.append(te)
    linhas = np.concatenate(linhas)
    notas = [np.vstack(v) for v in notas]
    prev = [np.vstack(v) for v in prev]
    grupos = temporada[linhas]
    N = len(linhas)
    xs, ys = x[linhas], y[linhas]
    obs = np.stack([xs > ys, xs == ys, xs < ys], axis=1).astype(float)
    temps = np.unique(grupos)
    print(f"{n} jogos (2012-2026); avaliados: {N} (a partir do 100º jogo da temporada, 2013-2026)")

    # 1. calibração
    odds = df.loc[linhas, ["oddH", "oddD", "oddA"]].to_numpy(dtype=float)
    ok = np.isfinite(odds).all(axis=1)
    inv = 1 / odds[ok]
    mercado = inv / inv.sum(axis=1, keepdims=True)
    print("\n1. CALIBRAÇÃO: frequência média prevista vs. observada (todos os jogos avaliados)")
    print(f"   {'':<16}{'vitória':>9}{'empate':>9}{'derrota':>9}")
    print(f"   {'observado':<16}{obs[:, 0].mean():>9.1%}{obs[:, 1].mean():>9.1%}{obs[:, 2].mean():>9.1%}")
    for v, nome in enumerate(VARIANTES):
        print(f"   {nome:<16}{prev[v][:, 0].mean():>9.1%}{prev[v][:, 1].mean():>9.1%}{prev[v][:, 2].mean():>9.1%}")
    print(f"   {'mercado (AvgC)':<16}{mercado[:, 0].mean():>9.1%}{mercado[:, 1].mean():>9.1%}"
          f"{mercado[:, 2].mean():>9.1%}   (jogos com odds: {ok.sum()}; observado neles: "
          f"{obs[ok, 1].mean():.1%} de empates)")
    ep_emp = math.sqrt(obs[:, 1].mean() * (1 - obs[:, 1].mean()) / N)
    print(f"   erro padrão do empate observado: ±{ep_emp:.1%}")
    print("\n   Empate por temporada: observado | V0 atual | V3 k est. | V4 rho+k | mercado")
    for s in temps:
        mk = grupos == s
        mo = mk[ok]
        print(f"   {s}  {obs[mk, 1].mean():>8.1%} {prev[0][mk, 1].mean():>9.1%} {prev[3][mk, 1].mean():>9.1%}"
              f" {prev[4][mk, 1].mean():>9.1%} {mercado[mo, 1].mean() if mo.any() else float('nan'):>9.1%}")
    print("\n   Faixas da probabilidade de empate prevista pela V0 (calibra por faixa?):")
    print(f"   {'faixa':<12}{'jogos':>7}{'prev. V0':>10}{'observado':>11}{'prev. V3':>10}")
    pe0 = prev[0][:, 1]
    cortes = np.quantile(pe0, [0, .25, .5, .75, 1])
    for lo, hi in zip(cortes[:-1], cortes[1:]):
        mk = (pe0 >= lo) & (pe0 <= hi)
        print(f"   {f'{lo:.0%}-{hi:.0%}':<12}{mk.sum():>7}{pe0[mk].mean():>10.1%}{obs[mk, 1].mean():>11.1%}"
              f"{prev[3][mk, 1].mean():>10.1%}")

    # 2. backtest
    print("\n2. BACKTEST WALK-FORWARD (diferença vs. V0; log: + = melhor; RPS: - = melhor)")
    print("   ± EP por jogo / [EP agrupado por temporada]")
    base = notas[0]
    print(f"   V0: log-placar {base[:, 0].mean():.4f} | log-resultado {base[:, 1].mean():.4f} | RPS {base[:, 2].mean():.4f}")
    print(f"   {'variante':<16}{'dif. log-placar':>32}{'dif. log-resultado':>32}{'dif. RPS':>32}{'temp. melhores':>16}")
    for v in range(1, len(VARIANTES)):
        txt = []
        for col in (0, 1, 2):
            dd = notas[v][:, col] - base[:, col]
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(N):.5f} [{mt.ep_agrupado(dd, grupos):.5f}]")
        dd = notas[v][:, 0] - base[:, 0]
        mel = sum(dd[grupos == s].mean() > 0 for s in temps)
        print(f"   {VARIANTES[v]:<16}{txt[0]:>32}{txt[1]:>32}{txt[2]:>32}{f'{mel} de {len(temps)}':>16}")

    # parâmetros estimados ao longo do tempo (último valor de cada temporada)
    print("\n   Parâmetros estimados (valor ao fim de cada temporada, usando só jogos anteriores):")
    print(f"   {'temp.':<7}{'rho (V2)':>10}{'k (V3)':>9}{'rho (V4)':>10}{'k (V4)':>9}")
    for s in temps:
        ult = {v: [p for p in params[v] if p[0] == s][-1] for v in (2, 3, 4)}
        print(f"   {s:<7}{ult[2][1]:>+10.3f}{ult[3][2]:>9.3f}{ult[4][1]:>+10.3f}{ult[4][2]:>9.3f}")

    # --------------------------- Z4 de 2026 ---------------------------
    corte = n                                            # ajuste final: todos os jogos treináveis
    finais = [parametros_da_variante(v, acum, corte) for v in range(len(VARIANTES))]
    print("\n3. PARÂMETROS COM TODOS OS JOGOS (usados na simulação de 2026)")
    for v, (rho, k) in enumerate(finais):
        print(f"   {VARIANTES[v]:<16} rho = {rho:+.3f}   k = {k:.4f}")

    t26 = df[df["temporada"] == 2026]
    times = sorted(set(t26["mandante"]) | set(t26["visitante"]))
    T = len(times)
    idx20 = {t: i for i, t in enumerate(times)}
    sel = temporada >= 2023
    w = 0.5 ** (2026 - temporada[sel])
    at, de, mc, mf = mt.forcas(T_all, c[sel], f[sel], x[sel], y[sel], w, 0.0)
    jogados = set(zip(t26["mandante"], t26["visitante"]))
    restantes = [(a, b) for a, b in itertools.permutations(times, 2) if (a, b) not in jogados]
    J = len(restantes)
    rc = np.array([idx20[a] for a, _ in restantes])
    rf = np.array([idx20[b] for _, b in restantes])
    clube_c = np.array([indice[a] for a, _ in restantes])
    clube_f = np.array([indice[b] for _, b in restantes])
    lam_r = at[clube_c] * de[clube_f] * mc
    mu_r = at[clube_f] * de[clube_c] * mf

    pts = np.zeros(T)
    vit, gp, gcn = np.zeros(T), np.zeros(T), np.zeros(T)
    for _, j in t26.iterrows():
        for t, pro, con in ((j["mandante"], j["gols_mandante"], j["gols_visitante"]),
                            (j["visitante"], j["gols_visitante"], j["gols_mandante"])):
            i = idx20[t]
            gp[i] += pro
            gcn[i] += con
            pts[i] += 3 if pro > con else 1 if pro == con else 0
            vit[i] += pro > con
    base_tab = {"pts": pts, "vit": vit, "gp": gp, "gc": gcn}
    print(f"\n4. Z4 E TÍTULO EM 2026: {J} jogos restantes, {n_sim:,} simulações por variante "
          f"(mesma semente e mesmos números aleatórios)".replace(",", "."))

    z4, titulo, emp_esp, pts_final = [], [], [], []
    for v, (rho, k) in enumerate(finais):
        P = tabela(lam_r, mu_r, rho, k).reshape(J, -1)
        emp_esp.append(np.trace(P.reshape(J, MAX + 1, MAX + 1), axis1=1, axis2=2).mean())
        cont, emp_sim = simular_2026(P, rc, rf, base_tab, T, n_sim)
        z4.append(cont[:, T - 4:].sum(axis=1) / n_sim)
        titulo.append(cont[:, 0] / n_sim)
    print("   Empates esperados por jogo nos jogos restantes: " +
          " | ".join(f"{VARIANTES[v].split()[0]} {emp_esp[v]:.1%}" for v in range(len(VARIANTES))))

    # confere com o modelo principal (distribuicao_posicoes.csv), se existir
    arq = RAIZ / "dados" / "distribuicao_posicoes.csv"
    ref = None
    if arq.exists():
        dist = pd.read_csv(arq, index_col="time")
        ref = dist.iloc[:, -4:].sum(axis=1)
    ordem = np.argsort(-z4[0])
    erro_mc = 0.5 / math.sqrt(n_sim) * 100
    print(f"\n   Z4 (%). Erro de Monte Carlo ≤ {erro_mc:.2f} pp por variante; "
          f"diferenças entre variantes são mais precisas (mesmos sorteios).")
    cab = f"   {'time':<16}" + "".join(f"{nome.split()[0]:>7}" for nome in VARIANTES)
    cab += f"{'V3-V0':>8}{'V4-V0':>8}" + (f"{'modelo final*':>14}" if ref is not None else "")
    print(cab)
    for i in ordem:
        if max(z4[v][i] for v in range(len(VARIANTES))) < 0.0005:   # Z4 praticamente nulo: omite
            continue
        linha = f"   {times[i] + (' *' if times[i] in FOCO else ''):<16}"
        linha += "".join(f"{z4[v][i] * 100:>7.1f}" for v in range(len(VARIANTES)))
        linha += f"{(z4[3][i] - z4[0][i]) * 100:>+8.1f}{(z4[4][i] - z4[0][i]) * 100:>+8.1f}"
        if ref is not None:
            linha += f"{ref[times[i]] * 100:>14.1f}"
        print(linha)
    print("   (* time em destaque; 'modelo final' = dados/distribuicao_posicoes.csv, só para conferir a V0)")
    print(f"\n   Título: " + " | ".join(
        f"{times[i]} " + "/".join(f"{titulo[v][i] * 100:.1f}" for v in range(len(VARIANTES)))
        for i in np.argsort(-titulo[0])[:2]))
    print(f"   Maior mudança absoluta no Z4 (V0 -> cada variante): " + " | ".join(
        f"{VARIANTES[v].split()[0]} {np.abs(z4[v] - z4[0]).max() * 100:.1f} pp" for v in range(1, len(VARIANTES))))

    pd.DataFrame({"time": times, **{VARIANTES[v]: z4[v] for v in range(len(VARIANTES))}}).set_index(
        "time").round(5).to_csv(RAIZ / "dados" / "experimento_calibracao_empate_z4.csv")


if __name__ == "__main__":
    main()
