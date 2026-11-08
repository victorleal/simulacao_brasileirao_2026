"""
Teste: existe "moral do time" (momentum) além da força estimada?

Pergunta: depois de uma vitória (em especial uma vitória inesperada), de uma boa sequência ou de
vários empates seguidos, o time rende MAIS (ou menos) do que a força dele já prevê?

BASE (igual ao modelo final, simulacao_final.py, com rho fixo):
    ataque/defesa pelo atalho (gols / média da liga), temporada atual peso 1 e as 3 anteriores com
    peso 0,5^k; Poisson + Dixon-Coles com rho = -0,105. Para CADA jogo de 2012 a 2026 a base é
    calculada só com jogos de datas anteriores (walk-forward). Em jogos com menos de 100 jogos na
    temporada (só usados para calcular as variáveis de "moral", nunca avaliados) a força ganha 1
    jogo fictício na média da liga, para não dar lambda = 0 a promovidos sem histórico.

MORAL (variáveis de cada time ANTES do jogo, só com jogos anteriores da mesma temporada; 0 se não
houver jogo anterior):
    res_ult        resultado do último jogo: +1 vitória, 0 empate, -1 derrota
    surpresa_ult   pontos no último jogo menos os pontos esperados pela base naquele jogo
                   (vencer um adversário mais forte = surpresa maior; é o "venceu o Botafogo")
    gols_surp_ult  (gols pró - esperado) - (gols contra - esperado) no último jogo
    forma5_ajust   média de (pontos - pontos esperados) nos últimos 5 jogos (soma / 5)
                   = forma recente já descontada a força dos adversários
    ewma_surpresa  média móvel exponencial da surpresa de gols (meia-vida ~3 jogos): é um
                   "estado dinâmico" tipo Elo/filtro, com ganho estimado pelos dados
    empates_seg    empates seguidos até o último jogo (máx. 5)
    sem_vencer     jogos seguidos sem vencer (máx. 8)

MODELO COM MORAL:
    log(lambda_mandante) = log(lambda_base) + gama * z_mandante + delta * z_visitante
    log(lambda_visitante) = log(mu_base)    + gama * z_visitante + delta * z_mandante
    gama  = efeito da moral do próprio time sobre os gols que ele faz
    delta = efeito da moral do adversário sobre os gols que o time faz
    gama e delta: máxima verossimilhança de Poisson (Newton), com lambda_base como "offset",
    ajustados para cada data SÓ com jogos anteriores (de todas as temporadas desde 2012).

AVALIAÇÃO: jogos a partir do 100º de cada temporada, 2013 a 2026 (mesmo corte dos outros
backtests). Diferença pareada vs. base em log-score do placar, do resultado (V/E/D) e RPS, com erro
padrão por jogo e erro padrão agrupado por temporada.

Também: estimativa com todos os jogos (efeito em % e erro padrão), e uma tabela de calibração para
"time que vem empatando": vitória observada vs. prevista pela base e pelo mercado (odds AvgC).

Como rodar:
    python experimentos/moral_do_time.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

import ajuste_mle_backtest as m

RHO = -0.105
K_TEMPORADAS, PESO = 3, 0.5
MIN_JOGOS_AVALIAR = m.JOGOS_MINIMOS_BACKTEST          # 100
PRIMEIRA_AVALIADA = 2013
ARQ_CACHE = Path(__file__).resolve().parent.parent / "dados" / "BRA_football_data.csv"
VARIAVEIS = ["res_ult", "surpresa_ult", "gols_surp_ult", "forma5_ajust", "ewma_surpresa",
             "empates_seg", "sem_vencer"]
MODELOS = {nome: [nome] for nome in VARIAVEIS}
MODELOS["todas"] = VARIAVEIS
ALFA_EWMA = 1 - 0.5 ** (1 / 3)                       # meia-vida de 3 jogos


def carregar():
    bruto = pd.read_csv(ARQ_CACHE if ARQ_CACHE.exists() else m.URL_DADOS)
    j = bruto[(bruto["League"] == "Serie A") & bruto["HG"].notna()]
    df = pd.DataFrame({
        "temporada": j["Season"].astype(int),
        "data": pd.to_datetime(j["Date"], format="%d/%m/%Y"),
        "mandante": j["Home"], "visitante": j["Away"],
        "gols_mandante": j["HG"].astype(int), "gols_visitante": j["AG"].astype(int),
        "oddH": j["AvgCH"], "oddD": j["AvgCD"], "oddA": j["AvgCA"],
    }).sort_values(["temporada", "data"], kind="stable").reset_index(drop=True)
    return df


def forcas(T, c, f, x, y, w, pseudo):
    """Atalho ponderado; `pseudo` jogos fictícios na média da liga (só antes do 100º jogo)."""
    if w.sum() == 0:                                     # 1ª rodada de 2012: nenhum dado ainda
        return np.ones(T), np.ones(T), 1.5, 1.1
    mc, mf = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    ml = (mc + mf) / 2
    pro = np.bincount(c, w * x, T) + np.bincount(f, w * y, T) + pseudo * ml
    contra = np.bincount(c, w * y, T) + np.bincount(f, w * x, T) + pseudo * ml
    peso = np.bincount(c, w, T) + np.bincount(f, w, T) + pseudo
    ok = peso > 0
    at = np.where(ok, pro / np.where(ok, peso, 1) / ml, 1.0)
    de = np.where(ok, contra / np.where(ok, peso, 1) / ml, 1.0)
    return at, de, mc, mf


def passo1_base(df, T, c, f, x, y):
    """lambda e mu da base para todos os jogos (walk-forward) e a posição do jogo na temporada."""
    n = len(df)
    lam, mu, pos = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    temporada, data = df["temporada"].to_numpy(), df["data"].to_numpy()
    por_temp = {s: np.where(temporada == s)[0] for s in np.unique(temporada)}
    for s, idx_s in por_temp.items():
        ds = data[idx_s]
        for d in np.unique(ds):
            atual = idx_s[ds < d]
            te = idx_s[ds == d]
            idx, pesos = [atual], [np.ones(len(atual))]
            for k in range(1, K_TEMPORADAS + 1):
                if s - k in por_temp:
                    idx.append(por_temp[s - k])
                    pesos.append(np.full(len(por_temp[s - k]), PESO ** k))
            ii, ww = np.concatenate(idx), np.concatenate(pesos)
            pseudo = 1.0 if len(atual) < MIN_JOGOS_AVALIAR else 0.0
            at, de, mc, mf = forcas(T, c[ii], f[ii], x[ii], y[ii], ww, pseudo)
            lam[te] = at[c[te]] * de[f[te]] * mc
            mu[te] = at[f[te]] * de[c[te]] * mf
            pos[te] = len(atual)
    return lam, mu, pos


def passo2_variaveis(df, c, f, x, y, lam, mu):
    """Variáveis de moral do mandante (ZH) e do visitante (ZA), antes de cada jogo."""
    P = m.tabela_placares(lam, mu, RHO)
    pv = np.tril(P, -1).sum(axis=(1, 2))
    pe = np.trace(P, axis1=1, axis2=2)
    pd_ = np.triu(P, 1).sum(axis=(1, 2))
    esp_casa, esp_fora = 3 * pv + pe, 3 * pd_ + pe        # pontos esperados de cada lado
    n = len(df)
    ZH, ZA = np.zeros((n, len(VARIAVEIS))), np.zeros((n, len(VARIAVEIS)))
    temporada = df["temporada"].to_numpy()
    estado = {}                                            # (temporada, time) -> dict
    for i in range(n):                                     # df está em ordem de data
        for lado, time, Z in ((0, c[i], ZH), (1, f[i], ZA)):
            e = estado.get((temporada[i], time))
            if e is not None:
                Z[i] = [e["res"], e["surp"], e["gsurp"], sum(e["ult5"]) / 5, e["ewma"],
                        min(e["emp"], 5), min(e["semv"], 8)]
        # atualiza o estado depois do jogo (só afeta jogos de datas futuras do mesmo time)
        for time, gp, gc, lp, lc, esp in ((c[i], x[i], y[i], lam[i], mu[i], esp_casa[i]),
                                          (f[i], y[i], x[i], mu[i], lam[i], esp_fora[i])):
            e = estado.setdefault((temporada[i], time),
                                  {"res": 0, "surp": 0.0, "gsurp": 0.0, "ult5": [], "ewma": 0.0,
                                   "emp": 0, "semv": 0})
            pts = 3 if gp > gc else 1 if gp == gc else 0
            e["res"] = 1 if gp > gc else 0 if gp == gc else -1
            e["surp"] = pts - esp
            e["gsurp"] = (gp - lp) - (gc - lc)
            e["ult5"] = (e["ult5"] + [pts - esp])[-5:]
            e["ewma"] = (1 - ALFA_EWMA) * e["ewma"] + ALFA_EWMA * e["gsurp"]
            e["emp"] = e["emp"] + 1 if gp == gc else 0
            e["semv"] = e["semv"] + 1 if gp <= gc else 0
    return ZH, ZA, pv, pe, pd_


def montar_X(ZH, ZA, cols):
    """Linhas 0..n-1: gols do mandante ([z_mand, z_visit]); n..2n-1: gols do visitante."""
    k = [VARIAVEIS.index(v) for v in cols]
    return np.vstack([np.hstack([ZH[:, k], ZA[:, k]]), np.hstack([ZA[:, k], ZH[:, k]])])


def newton(X, o, g, beta=None):
    """Máxima verossimilhança de Poisson com offset o: devolve (beta, log-veross., hessiana)."""
    beta = np.zeros(X.shape[1]) if beta is None else beta.copy()
    for _ in range(30):
        mu_ = np.exp(o + X @ beta)
        H = X.T @ (mu_[:, None] * X)
        passo = np.linalg.solve(H + 1e-9 * np.eye(len(beta)), X.T @ (g - mu_))
        beta += passo
        if np.abs(passo).max() < 1e-9:
            break
    eta = o + X @ beta
    return beta, (g * eta - np.exp(eta)).sum(), X.T @ (np.exp(eta)[:, None] * X)


def notas(lam, mu, xx, yy):
    P = m.tabela_placares(lam, mu, RHO)
    return np.array([m.notas_do_jogo(P[j], xx[j], yy[j]) for j in range(len(xx))])


def ep_agrupado(d, grupos):
    """Erro padrão da média de d agrupando por temporada (jogos da mesma temporada correlacionados)."""
    n = len(d)
    r = d - d.mean()
    somas = np.array([r[grupos == s].sum() for s in np.unique(grupos)])
    G = len(somas)
    return math.sqrt((somas ** 2).sum() * G / (G - 1)) / n


def main():
    df = carregar()
    times = sorted(set(df["mandante"]) | set(df["visitante"]))
    T = len(times)
    indice = {t: i for i, t in enumerate(times)}
    c = df["mandante"].map(indice).to_numpy()
    f = df["visitante"].map(indice).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    temporada, data = df["temporada"].to_numpy(), df["data"].to_numpy()
    n = len(df)

    lam, mu, pos = passo1_base(df, T, c, f, x, y)
    ZH, ZA, pv, pe, pd_ = passo2_variaveis(df, c, f, x, y, lam, mu)
    o = np.concatenate([np.log(lam), np.log(mu)])
    g = np.concatenate([x, y])
    treinavel = pos >= MIN_JOGOS_AVALIAR                    # jogos com a base "de verdade"
    avaliar = treinavel & (temporada >= PRIMEIRA_AVALIADA)
    print(f"{n} jogos (2012-2026); avaliados: {avaliar.sum()} (a partir do 100º jogo, "
          f"{PRIMEIRA_AVALIADA}-2026)")

    Zall = np.vstack([ZH[avaliar], ZA[avaliar]])
    print("\nVariáveis (sobre os jogos-time avaliados): média, desvio padrão")
    for k, v in enumerate(VARIAVEIS):
        print(f"  {v:<15}{Zall[:, k].mean():+.3f}  {Zall[:, k].std():.3f}")

    # ------------------------------------------------------------------
    # A. Estimativa com todos os jogos avaliáveis (offset = base fora da amostra)
    # ------------------------------------------------------------------
    sel2 = np.concatenate([avaliar, avaliar])
    ll0 = (g[sel2] * o[sel2] - np.exp(o[sel2])).sum()
    print("\nA. EFEITO ESTIMADO COM TODOS OS JOGOS (Poisson com a base como offset)")
    print("   efeito = mudança % nos gols esperados por 1 desvio padrão da variável (± 1 erro padrão)")
    print(f"   {'variável':<15}{'próprio time (gama)':>24}{'adversário (delta)':>24}{'p (RV, 2 gl)':>14}")
    for v in VARIAVEIS:
        X = montar_X(ZH, ZA, [v])
        beta, ll1, H = newton(X[sel2], o[sel2], g[sel2])
        ep = np.sqrt(np.diag(np.linalg.inv(H)))
        sd = Zall[:, VARIAVEIS.index(v)].std()
        lr = 2 * (ll1 - ll0)
        p = math.exp(-lr / 2)                                # qui-quadrado com 2 gl
        txt = [f"{(math.exp(beta[j] * sd) - 1) * 100:+.2f}% ± {ep[j] * sd * 100:.2f}" for j in (0, 1)]
        print(f"   {v:<15}{txt[0]:>24}{txt[1]:>24}{p:>14.3f}")
    X = montar_X(ZH, ZA, VARIAVEIS)
    _, ll1, _ = newton(X[sel2], o[sel2], g[sel2])
    lr = 2 * (ll1 - ll0)
    gl = 2 * len(VARIAVEIS)
    p = math.exp(-lr / 2) * sum((lr / 2) ** k / math.factorial(k) for k in range(gl // 2))
    print(f"   {'todas juntas':<15}{'':>48}{p:>14.3f}   (RV = {lr:.1f}, {gl} gl)")

    # ------------------------------------------------------------------
    # B. Backtest walk-forward
    # ------------------------------------------------------------------
    resultados = {"base": []}
    resultados.update({k: [] for k in MODELOS})
    Xs = {k: montar_X(ZH, ZA, cols) for k, cols in MODELOS.items()}
    betas = {k: None for k in MODELOS}
    linhas_aval = []
    for s in range(PRIMEIRA_AVALIADA, temporada.max() + 1):
        idx_s = np.where((temporada == s) & avaliar)[0]
        for d in np.unique(data[idx_s]):
            te = idx_s[data[idx_s] == d]
            tr = np.where(treinavel & (data < d))[0]
            tr2 = np.concatenate([tr, tr + n])
            resultados["base"].append(notas(lam[te], mu[te], x[te], y[te]))
            for k, X in Xs.items():
                betas[k], _, _ = newton(X[tr2], o[tr2], g[tr2], betas[k])
                ef_c = np.exp(X[te] @ betas[k])
                ef_f = np.exp(X[te + n] @ betas[k])
                resultados[k].append(notas(lam[te] * ef_c, mu[te] * ef_f, x[te], y[te]))
            linhas_aval.append(te)
    linhas_aval = np.concatenate(linhas_aval)
    res = {k: np.vstack(v) for k, v in resultados.items()}
    grupos = temporada[linhas_aval]
    N = len(linhas_aval)
    base = res["base"]
    print(f"\nB. BACKTEST WALK-FORWARD em {N} jogos ({PRIMEIRA_AVALIADA}-2026; coeficientes re-estimados "
          f"a cada data só com jogos anteriores)")
    print(f"   base: log-placar {base[:, 0].mean():.4f} | log-resultado {base[:, 1].mean():.4f} | "
          f"RPS {base[:, 2].mean():.4f}")
    print("   diferença vs. base (log: + = melhor; RPS: - = melhor); ± EP por jogo / [EP agrupado por temporada]")
    print(f"   {'modelo':<15}{'dif. log-placar':>30}{'dif. log-resultado':>30}{'dif. RPS':>30}{'temp. melhores':>16}")
    temps = np.unique(grupos)
    for k in MODELOS:
        txt = []
        for col in (0, 1, 2):
            dd = res[k][:, col] - base[:, col]
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(N):.5f} [{ep_agrupado(dd, grupos):.5f}]")
        dd = res[k][:, 0] - base[:, 0]
        melhores = sum(dd[grupos == s].mean() > 0 for s in temps)
        print(f"   {k:<15}{txt[0]:>30}{txt[1]:>30}{txt[2]:>30}{f'{melhores} de {len(temps)}':>16}")

    print("\n   Por temporada, dif. log-placar (x1000) vs. base:")
    print("   " + f"{'temp.':<7}{'jogos':>6}" + "".join(f"{k[:12]:>13}" for k in MODELOS))
    for s in temps:
        msk = grupos == s
        print("   " + f"{s:<7}{msk.sum():>6}" +
              "".join(f"{(res[k][msk, 0] - base[msk, 0]).mean() * 1000:>+13.2f}" for k in MODELOS))
    print("\n   Coeficientes finais (último ajuste, todos os jogos até 2026): gama / delta por unidade")
    for k in VARIAVEIS:
        b = betas[k]
        print(f"   {k:<15} gama {b[0]:+.4f}  delta {b[1]:+.4f}")

    # ------------------------------------------------------------------
    # C. "Time que vem empatando deve vencer?" Calibração base vs. mercado
    # ------------------------------------------------------------------
    ok_odds = df[["oddH", "oddD", "oddA"]].notna().all(axis=1).to_numpy()
    inv = 1 / df[["oddH", "oddD", "oddA"]].to_numpy(dtype=float)
    mkt = inv / inv.sum(axis=1, keepdims=True)              # margem removida (normalização)
    # uma linha por time-jogo
    sel = np.where(avaliar & ok_odds)[0]
    emp = np.concatenate([ZH[sel, 5], ZA[sel, 5]])
    semv = np.concatenate([ZH[sel, 6], ZA[sel, 6]])
    venceu = np.concatenate([x[sel] > y[sel], y[sel] > x[sel]]).astype(float)
    empatou = np.concatenate([x[sel] == y[sel], x[sel] == y[sel]]).astype(float)
    p_base = np.concatenate([pv[sel], pd_[sel]])
    p_mkt = np.concatenate([mkt[sel, 0], mkt[sel, 2]])
    pe_base = np.concatenate([pe[sel], pe[sel]])
    pe_mkt = np.concatenate([mkt[sel, 1], mkt[sel, 1]])

    def tabela(var, faixas, titulo):
        print(f"\n   {titulo}")
        print(f"   {'faixa':<10}{'n':>6}{'vit. obs':>10}{'base':>8}{'mercado':>9}{'obs-base':>16}"
              f"{'obs-mercado':>16}{'merc-base':>11}{'emp. obs':>10}{'emp. base':>10}{'emp. merc':>10}")
        for nome, lo, hi in faixas:
            msk = (var >= lo) & (var <= hi)
            k = msk.sum()
            ob, pb, pm = venceu[msk], p_base[msk], p_mkt[msk]
            se_b = (ob - pb).std(ddof=1) / math.sqrt(k)
            se_m = (ob - pm).std(ddof=1) / math.sqrt(k)
            print(f"   {nome:<10}{k:>6}{ob.mean():>10.1%}{pb.mean():>8.1%}{pm.mean():>9.1%}"
                  f"{f'{(ob - pb).mean() * 100:+.1f} ± {se_b * 100:.1f}':>16}"
                  f"{f'{(ob - pm).mean() * 100:+.1f} ± {se_m * 100:.1f}':>16}"
                  f"{(pm - pb).mean() * 100:>+11.1f}"
                  f"{empatou[msk].mean():>10.1%}{pe_base[msk].mean():>10.1%}{pe_mkt[msk].mean():>10.1%}")

    print(f"\nC. CALIBRAÇÃO POR SEQUÊNCIA ({len(sel)} jogos com odds AvgC, {2 * len(sel)} jogos-time)")
    print("   vitória do time: observada vs. prevista pela base e pelo mercado (pontos percentuais, ± EP)")
    tabela(emp, [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3+", 3, 99)], "empates seguidos antes do jogo")
    tabela(semv, [("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), ("5+", 5, 99)], "jogos seguidos sem vencer")

    # ------------------------------------------------------------------
    # D. Poder: menor efeito detectável
    # ------------------------------------------------------------------
    print("\nD. PODER (com todos os jogos avaliáveis): menor efeito detectável ~ 2 erros padrão de gama")
    for v in ("res_ult", "surpresa_ult", "forma5_ajust"):
        X = montar_X(ZH, ZA, [v])
        _, _, H = newton(X[sel2], o[sel2], g[sel2])
        ep = math.sqrt(np.linalg.inv(H)[0, 0])
        sd = Zall[:, VARIAVEIS.index(v)].std()
        ganho = 0.5 * (2 * ep * sd) ** 2 * np.exp(o[sel2]).mean() * 2
        print(f"   {v:<15} EP(gama) por 1 DP = {ep * sd * 100:.2f}% dos gols -> detectável ~{2 * ep * sd * 100:.1f}%; "
              f"um efeito desse tamanho melhoraria o log-placar em só ~{ganho:.5f} por jogo")


if __name__ == "__main__":
    main()
