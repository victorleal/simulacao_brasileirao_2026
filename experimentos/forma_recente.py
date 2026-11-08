"""
Força do time = mistura da média da temporada com a forma recente (últimos N jogos).

    força = (1 - w) * força_da_temporada + w * força_dos_últimos_N_jogos

w = 0  -> modelo anterior (força constante, o atalho + Dixon-Coles)
w = 1  -> só a forma recente
0 < w < 1 -> a forma recente "puxada" para a média da temporada (reduz o ruído de poucos jogos)

O backtest testa várias combinações (N, w): para cada data, ajusta só com os jogos anteriores
e mede quanta probabilidade cada combinação deu ao que aconteceu. A melhor combinação é usada
na simulação final; se for w = 0, a conclusão é que a forma recente não ajuda.

Reaproveita funções de ajuste_mle_backtest.py.

Como rodar:
    python experimentos/forma_recente.py
"""

import numpy as np
import pandas as pd

import ajuste_mle_backtest as m

JANELAS = [8, 12, 20]
PESOS = [0.25, 0.5, 0.75, 1.0]


def forca_recente(T, ct, ft, xt, yt, n, media_liga):
    """Ataque e defesa de cada time usando só os últimos n jogos (os dados estão em ordem de data)."""
    ataque, defesa = np.empty(T), np.empty(T)
    for t in range(T):
        idx = np.where((ct == t) | (ft == t))[0][-n:]
        em_casa = ct[idx] == t
        ataque[t] = np.where(em_casa, xt[idx], yt[idx]).mean() / media_liga
        defesa[t] = np.where(em_casa, yt[idx], xt[idx]).mean() / media_liga
    return ataque, defesa


def lambdas(ataque, defesa, mc, mf, casa, fora):
    return ataque[casa] * defesa[fora] * mc, ataque[fora] * defesa[casa] * mf


def backtest(jogos, T, c, f, x, y):
    configs = [("temporada inteira (w=0)", None, 0.0)] + \
              [(f"N={n}, w={w}", n, w) for n in JANELAS for w in PESOS]
    notas = {nome: [] for nome, _, _ in configs}
    datas = jogos["data"].to_numpy()

    for data in np.unique(datas[m.JOGOS_MINIMOS_BACKTEST:]):
        tr = np.where(datas < data)[0]   # jogos anteriores (em ordem de data)
        te = np.where(datas == data)[0]
        if len(tr) < m.JOGOS_MINIMOS_BACKTEST:
            continue
        ct, ft, xt, yt = c[tr], f[tr], x[tr], y[tr]
        at_s, de_s, mc, mf, rho = m.ajustar_razao(T, ct, ft, xt, yt, com_rho=True)
        recente = {n: forca_recente(T, ct, ft, xt, yt, n, (mc + mf) / 2) for n in JANELAS}

        for nome, n, w in configs:
            if n is None:
                at, de = at_s, de_s
            else:
                at = (1 - w) * at_s + w * recente[n][0]
                de = (1 - w) * de_s + w * recente[n][1]
            for i in te:
                lam, mu = lambdas(at, de, mc, mf, np.array([c[i]]), np.array([f[i]]))
                notas[nome].append(m.notas_do_jogo(m.tabela_placares(lam, mu, rho)[0], x[i], y[i]))

    notas = {k: np.array(v) for k, v in notas.items()}
    ref = notas[configs[0][0]]
    n_jogos = len(ref)
    print(f"Backtest em {n_jogos} jogos (cada data prevista só com os jogos anteriores)")
    print("log-placar: maior = melhor | RPS: menor = melhor | dif. = vs. temporada inteira, ± erro padrão\n")
    print(f"{'combinação':<26}{'log-placar':>11}{'RPS':>8}{'dif. log-placar':>20}{'dif. RPS':>20}")
    for nome, _, _ in configs:
        v = notas[nome]
        if nome == configs[0][0]:
            d1 = d2 = "-"
        else:
            a, b = v[:, 0] - ref[:, 0], v[:, 2] - ref[:, 2]
            d1 = f"{a.mean():+.4f} ± {a.std(ddof=1) / np.sqrt(n_jogos):.4f}"
            d2 = f"{b.mean():+.4f} ± {b.std(ddof=1) / np.sqrt(n_jogos):.4f}"
        print(f"{nome:<26}{v[:, 0].mean():>11.4f}{v[:, 2].mean():>8.4f}{d1:>20}{d2:>20}")

    melhor = max(configs, key=lambda cfg: notas[cfg[0]][:, 0].mean())
    return melhor


def main():
    jogos = m.carregar_dados()
    times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
    T = len(times)
    indice = {t: i for i, t in enumerate(times)}
    c = jogos["mandante"].map(indice).to_numpy()
    f = jogos["visitante"].map(indice).to_numpy()
    x, y = jogos["gols_mandante"].to_numpy(), jogos["gols_visitante"].to_numpy()

    print()
    nome, n, w = backtest(jogos, T, c, f, x, y)
    print(f"\nMelhor combinação pelo log-placar: {nome}")
    print("(escolhida entre 13 combinações nos mesmos jogos: a nota dela é otimista)")

    # simulação final: baseline vs. melhor combinação, com todos os jogos
    at_s, de_s, mc, mf, rho = m.ajustar_razao(T, c, f, x, y, com_rho=True)
    resultados = {"temporada inteira": (at_s, de_s)}
    if n is not None:
        at_r, de_r = forca_recente(T, c, f, x, y, n, (mc + mf) / 2)
        resultados[nome] = ((1 - w) * at_s + w * at_r, (1 - w) * de_s + w * de_r)

    sims = {}
    for k, (at, de) in resultados.items():
        a, b, h = np.log(at * mf), np.log(de), np.log(mc / mf)
        sims[k] = m.simular(jogos, times, indice, a, b, h, rho, imprimir=False)

    print("\nProbabilidade de rebaixamento (Z4) e de título nas simulações finais:\n")
    z4 = pd.DataFrame({k: v["z4"] for k, v in sims.items()})
    z4.insert(0, "pts_hoje", sims["temporada inteira"]["pts_hoje"])
    z4 = z4.sort_values("temporada inteira", ascending=False).head(10)
    print(z4.to_string(formatters={c: "{:.1%}".format for c in z4.columns[1:]}))
    print()
    tit = pd.DataFrame({k: v["titulo"] for k, v in sims.items()}).loc[["Flamengo RJ", "Palmeiras"]]
    print(tit.to_string(formatters={c: "{:.1%}".format for c in tit.columns}))


if __name__ == "__main__":
    main()
