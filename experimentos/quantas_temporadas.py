"""
Quantas temporadas anteriores usar? Testa de 1 a 5 temporadas, com peso w^k para a temporada que
ficou k anos para trás (a anterior pesa w, a retrasada w^2, etc.).

Mesmo método de temporadas_anteriores.py, mas todas as configurações são avaliadas nas MESMAS
temporadas (2017 a 2026), as únicas que têm 5 temporadas de histórico no arquivo (que começa em 2012).

Como rodar:
    python experimentos/quantas_temporadas.py
"""

import numpy as np

import ajuste_mle_backtest as m
from temporadas_anteriores import RHO, carregar, forcas

K_MAX = 5
PESOS = (0.25, 0.5, 0.75, 1.0)
CONFIGS = [(0.0, 0)] + [(w, k) for k in range(1, K_MAX + 1) for w in PESOS]
REFERENCIA = (0.5, 2)  # a configuração escolhida antes (2 temporadas, w = 0,5)


def main():
    df = carregar()
    times = sorted(set(df["mandante"]) | set(df["visitante"]))
    T = len(times)
    indice = {t: i for i, t in enumerate(times)}
    c = df["mandante"].map(indice).to_numpy()
    f = df["visitante"].map(indice).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    temporada, data = df["temporada"].to_numpy(), df["data"].to_numpy()
    por_temporada = {s: np.where(temporada == s)[0] for s in np.unique(temporada)}
    primeira = min(por_temporada)
    testadas = [s for s in sorted(por_temporada) if s - K_MAX >= primeira]

    notas = {cfg: [] for cfg in CONFIGS}
    for s in testadas:
        idx_s = por_temporada[s]
        datas_s = data[idx_s]
        for d in np.unique(datas_s[m.JOGOS_MINIMOS_BACKTEST:]):
            atual = idx_s[datas_s < d]
            te = idx_s[datas_s == d]
            if len(atual) < m.JOGOS_MINIMOS_BACKTEST:
                continue
            for cfg in CONFIGS:
                w, K = cfg
                idx, pesos = [atual], [np.ones(len(atual))]
                for k in range(1, K + 1):
                    idx.append(por_temporada[s - k])
                    pesos.append(np.full(len(por_temporada[s - k]), w ** k))
                ii, ww = np.concatenate(idx), np.concatenate(pesos)
                at, de, mc, mf = forcas(T, c[ii], f[ii], x[ii], y[ii], ww)
                P = m.tabela_placares(at[c[te]] * de[f[te]] * mc, at[f[te]] * de[c[te]] * mf, RHO)
                for j, i in enumerate(te):
                    notas[cfg].append((s, *m.notas_do_jogo(P[j], x[i], y[i])))

    notas = {k: np.array(v) for k, v in notas.items()}
    base, ref = notas[CONFIGS[0]], notas[REFERENCIA]
    n = len(base)
    print(f"{n} jogos previstos nas temporadas {testadas[0]} a {testadas[-1]} ({len(testadas)} temporadas)")
    print("dif. log-placar: positivo = melhor | dif. RPS: negativo = melhor | ± erro padrão\n")
    print(f"{'temporadas':>10}{'w':>6}{'log-placar':>12}{'RPS':>8}{'dif. vs só atual':>20}"
          f"{'temp. melhores':>16}{'dif. vs 2 temp. w=0,5':>26}")
    resumo = {}
    for cfg in CONFIGS:
        v = notas[cfg]
        w, K = cfg
        d_base = v[:, 1] - base[:, 1]
        d_ref = v[:, 1] - ref[:, 1]
        if K == 0:
            print(f"{'0':>10}{'-':>6}{v[:, 1].mean():>12.4f}{v[:, 3].mean():>8.4f}{'-':>20}{'-':>16}{'-':>26}")
            continue
        vit = sum(1 for s in testadas if d_base[base[:, 0] == s].mean() > 0)
        resumo[cfg] = d_base.mean()
        marca = "  <- referência" if cfg == REFERENCIA else ""
        print(f"{K:>10}{w:>6}{v[:, 1].mean():>12.4f}{v[:, 3].mean():>8.4f}"
              f"{f'{d_base.mean():+.4f} ± {d_base.std(ddof=1) / np.sqrt(n):.4f}':>20}"
              f"{f'{vit} de {len(testadas)}':>16}"
              f"{(f'{d_ref.mean():+.4f} ± {d_ref.std(ddof=1) / np.sqrt(n):.4f}' if cfg != REFERENCIA else '-'):>26}{marca}")

    print("\nMelhor w para cada número de temporadas (dif. log-placar vs. só a temporada atual):")
    for K in range(1, K_MAX + 1):
        melhor = max((cfg for cfg in resumo if cfg[1] == K), key=resumo.get)
        print(f"  {K} temporada(s): w = {melhor[0]}  ({resumo[melhor]:+.4f})")


if __name__ == "__main__":
    main()
