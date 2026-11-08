"""
Backtest do CENÁRIO que estamos analisando: fim de campeonato, a 4 rodadas do fim.

Para cada temporada passada (2013-2025) pega o estado depois de 338 de 380 jogos (como em 2026),
roda o mesmo procedimento do modelo final e compara as probabilidades de título e de Z4 com o que
de fato aconteceu naquela temporada.

Variantes:
  A  modelo final: força com a temporada atual + até 3 anteriores (peso 0,5^k), Poisson + Dixon-Coles
  B  só a temporada atual (sem passado)
  C  times iguais: todos com a mesma força, só a tabela atual e o mando de campo decidem

Se A errar muito, o modelo não serve para este cenário. Se C for parecido com A, a força dos times
não está acrescentando nada além da tabela.

Como rodar:
    python experimentos/backtest_fim_de_temporada.py
"""

import numpy as np
import pandas as pd

import ajuste_mle_backtest as m
from temporadas_anteriores import carregar, forcas

JOGOS_NO_CORTE = 338          # de 380: igual ao estado de 2026
PESO, K_MAX = 0.5, 3
N_SIMS = 40_000
TEMPORADAS = range(2013, 2026)
Z4 = 4


def estimar_rho(lam, mu, x, y):
    """rho de Dixon-Coles por máxima verossimilhança em grade (como em simulacao_final.py)."""
    r = m.GRADE_RHO[:, None]
    tau = np.ones((len(m.GRADE_RHO), len(x)))
    m00, m01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
    m10, m11 = (x == 1) & (y == 0), (x == 1) & (y == 1)
    tau[:, m00] = 1 - r * (lam * mu)[m00]
    tau[:, m01] = 1 + r * lam[m01]
    tau[:, m10] = 1 + r * mu[m10]
    tau[:, m11] = 1 - r
    ll = np.where((tau > 0).all(axis=1), np.log(np.where(tau > 0, tau, 1)).sum(axis=1), -np.inf)
    return m.GRADE_RHO[np.argmax(ll)]


def tabela_final(jogos):
    """Posição final de cada time (0 = campeão): pontos, vitórias, saldo, gols pró."""
    t = {}
    for r in jogos.itertuples():
        for time, pro, con in ((r.mandante, r.gols_mandante, r.gols_visitante),
                               (r.visitante, r.gols_visitante, r.gols_mandante)):
            d = t.setdefault(time, [0, 0, 0, 0])
            d[0] += 3 if pro > con else (1 if pro == con else 0)
            d[1] += pro > con
            d[2] += pro - con
            d[3] += pro
    ordem = sorted(t, key=lambda k: tuple(-v for v in t[k]))
    return {time: i for i, time in enumerate(ordem)}, {k: v[0] for k, v in t.items()}


def main():
    df = carregar()
    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    idx_clube = {t: i for i, t in enumerate(clubes)}
    N = len(clubes)
    c = df["mandante"].map(idx_clube).to_numpy()
    f = df["visitante"].map(idx_clube).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    temporada = df["temporada"].to_numpy()
    por_temp = {s: np.where(temporada == s)[0] for s in np.unique(temporada)}
    primeira = min(por_temp)

    variantes = ["A", "B", "C"]
    linhas = []        # um registro por (temporada, time, variante)
    resumo_temp = []
    for s in TEMPORADAS:
        idx_s = por_temp[s]
        corte = round(len(idx_s) * JOGOS_NO_CORTE / 380)
        jogados_idx, todos_idx = idx_s[:corte], idx_s
        jogados = df.loc[jogados_idx, ["mandante", "visitante", "gols_mandante", "gols_visitante"]].reset_index(drop=True)
        times = sorted(set(jogados["mandante"]) | set(jogados["visitante"]))
        indice = {t: i for i, t in enumerate(times)}
        ids = [idx_clube[t] for t in times]

        posicao_final, pts_final = tabela_final(df.loc[todos_idx])
        campeao = min(posicao_final, key=posicao_final.get)
        n_times = len(times)
        _, pts_corte = tabela_final(df.loc[jogados_idx])
        pts_17 = sorted(pts_corte.values())[Z4]   # pontos do 17º colocado no corte

        for var in variantes:
            if var == "C":
                mc, mf = x[jogados_idx].mean(), y[jogados_idx].mean()
                at = de = np.ones(N)
            else:
                ii, ww = [jogados_idx], [np.ones(len(jogados_idx))]
                if var == "A":
                    for k in range(1, K_MAX + 1):
                        if s - k in por_temp:
                            ii.append(por_temp[s - k])
                            ww.append(np.full(len(por_temp[s - k]), PESO ** k))
                ii, ww = np.concatenate(ii), np.concatenate(ww)
                at, de, mc, mf = forcas(N, c[ii], f[ii], x[ii], y[ii], ww)
            cj, fj = c[jogados_idx], f[jogados_idx]
            lam, mu = at[cj] * de[fj] * mc, at[fj] * de[cj] * mf
            rho = estimar_rho(lam, mu, x[jogados_idx], y[jogados_idx])

            a, b, h = np.log(at[ids] * mf), np.log(de[ids]), np.log(mc / mf)
            m.N_SIMULACOES = N_SIMS
            r = m.simular(jogados, times, indice, a, b, h, rho, imprimir=False)
            for t in times:
                linhas.append({"temporada": s, "time": t, "variante": var,
                               "p_z4": r.loc[t, "z4"], "p_titulo": r.loc[t, "titulo"],
                               "z4": int(posicao_final[t] >= n_times - Z4),
                               "campeao": int(t == campeao),
                               "perto_z4": int(pts_corte[t] <= pts_17 + 6 and pts_corte[t] >= pts_17 - 6)})
        resumo_temp.append((s, campeao, [t for t in times if posicao_final[t] >= n_times - Z4], times))
        print(f"  {s} ok", end="\r")

    res = pd.DataFrame(linhas)
    print(" " * 20)

    # --- Z4 e título: Brier score e log-loss por variante ---
    def metricas(d, pcol, ycol):
        p, y_ = d[pcol].to_numpy(), d[ycol].to_numpy()
        pc = np.clip(p, 1e-3, 1 - 1e-3)
        return ((p - y_) ** 2).mean(), -(y_ * np.log(pc) + (1 - y_) * np.log(1 - pc)).mean()

    n_ts = len(res[res.variante == "A"])
    print(f"{len(list(TEMPORADAS))} temporadas ({TEMPORADAS[0]}-{TEMPORADAS[-1]}), {n_ts} times-temporada, "
          f"estado após {JOGOS_NO_CORTE} de 380 jogos. Menor = melhor.\n")
    print(f"{'':<34}{'Brier Z4':>10}{'logloss Z4':>12}{'Brier título':>14}{'logloss título':>16}")
    nomes = {"A": "A modelo final", "B": "B só temporada atual", "C": "C times iguais (só tabela)"}
    for var in variantes:
        d = res[res.variante == var]
        bz, lz = metricas(d, "p_z4", "z4")
        bt, lt = metricas(d, "p_titulo", "campeao")
        print(f"{nomes[var]:<34}{bz:>10.4f}{lz:>12.4f}{bt:>14.4f}{lt:>16.4f}")

    # só os times em disputa (até 6 pontos do 17º no corte): onde a previsão realmente importa
    d_ = res[res.perto_z4 == 1]
    print(f"\nSó times a até 6 pontos do 17º colocado no corte ({len(d_[d_.variante == 'A'])} times-temporada):")
    print(f"{'':<34}{'Brier Z4':>10}{'logloss Z4':>12}")
    for var in variantes:
        bz, lz = metricas(d_[d_.variante == var], "p_z4", "z4")
        print(f"{nomes[var]:<34}{bz:>10.4f}{lz:>12.4f}")

    # temporadas em que A foi melhor que B e que C (Brier de Z4 somado na temporada)
    por_s = res.assign(e=(res.p_z4 - res.z4) ** 2).groupby(["temporada", "variante"])["e"].sum().unstack()
    print(f"\nTemporadas em que A teve menor erro de Z4 que B: {(por_s.A < por_s.B).sum()} de {len(por_s)}; "
          f"que C: {(por_s.A < por_s.C).sum()} de {len(por_s)}")

    # calibração do Z4 (modelo A)
    A = res[res.variante == "A"]
    print("\nCalibração do Z4 (modelo A): probabilidade prevista x frequência observada")
    print(f"{'faixa prevista':<16}{'n':>5}{'média prevista':>16}{'observado':>11}")
    for lo, hi in ((0, .02), (.02, .10), (.10, .30), (.30, .60), (.60, .90), (.90, 1.01)):
        g = A[(A.p_z4 >= lo) & (A.p_z4 < hi)]
        if len(g):
            print(f"{f'{lo:.0%} a {min(hi, 1):.0%}':<16}{len(g):>5}{g.p_z4.mean():>16.1%}{g.z4.mean():>11.1%}")

    # título
    print("\nCampeão de cada temporada e rebaixados: probabilidade que o modelo A dava (no corte)")
    print(f"{'temp.':<7}{'campeão':<16}{'P(título)':>10}   rebaixados (P Z4)")
    for s, camp, rebs, _ in resumo_temp:
        pc = A[(A.temporada == s) & (A.time == camp)].p_titulo.iloc[0]
        txt = ", ".join(f"{t} {A[(A.temporada == s) & (A.time == t)].p_z4.iloc[0]:.0%}" for t in rebs)
        print(f"{s:<7}{camp:<16}{pc:>10.0%}   {txt}")


if __name__ == "__main__":
    main()
