"""
Teste: usar as temporadas anteriores melhora a previsão da temporada atual?

Para cada temporada de 2013 a 2026, prevê-se cada jogo (a partir do 100º da temporada) usando só
o que era conhecido até aquela data:
    - jogos da temporada em curso, peso 1
    - jogos da temporada anterior com peso w, e da retrasada com peso w^2 (se K = 2)

w = 0 é o modelo atual (só a temporada corrente). A comparação é feita jogo a jogo (diferença
pareada), em ~3.800 jogos, e também temporada por temporada, para ver se o ganho (ou perda)
some em anos atípicos: 2014/2018/2022/2026 (Copa do Mundo) e 2020 (pandemia).

Modelo: Poisson + Dixon-Coles, ataque/defesa pelo atalho (gols / média da liga), com rho fixo em
-0,105 (valor estimado em 2026) para isolar o efeito dos dados usados na força dos times.

Como rodar:
    python experimentos/temporadas_anteriores.py
"""

import numpy as np
import pandas as pd

import ajuste_mle_backtest as m

RHO = -0.105
CONFIGS = [(0.0, 0)] + [(w, k) for k in (1, 2) for w in (0.25, 0.5, 0.75, 1.0)]  # (w, nº de temporadas)
ATIPICAS = {2014: "Copa", 2018: "Copa", 2020: "pandemia", 2022: "Copa", 2026: "Copa"}


def carregar():
    bruto = pd.read_csv(m.URL_DADOS)
    j = bruto[(bruto["League"] == "Serie A") & bruto["HG"].notna()]
    df = pd.DataFrame({
        "temporada": j["Season"].astype(int),
        "data": pd.to_datetime(j["Date"], format="%d/%m/%Y"),
        "mandante": j["Home"], "visitante": j["Away"],
        "gols_mandante": j["HG"].astype(int), "gols_visitante": j["AG"].astype(int),
    }).sort_values(["temporada", "data"], kind="stable").reset_index(drop=True)
    return df


JOGOS_FICTICIOS = 10     # encolhimento usado no modelo final (simulacao_final.py); os testes antigos usam 0


def forcas(T, c, f, x, y, w, fictic=0.0):
    """
    Ataque, defesa e médias da liga (ponderadas por w) a partir de jogos c, f, x, y.
    `fictic` = nº de jogos fictícios com desempenho médio da liga somados a cada time (encolhimento:
    quem tem poucos jogos é puxado para ataque = defesa = 1,00). 0 = o atalho puro.
    """
    mc, mf = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    media_liga = (mc + mf) / 2
    pro = np.bincount(c, w * x, T) + np.bincount(f, w * y, T)
    contra = np.bincount(c, w * y, T) + np.bincount(f, w * x, T)
    peso = np.bincount(c, w, T) + np.bincount(f, w, T)
    if fictic > 0:
        return ((pro + fictic * media_liga) / ((peso + fictic) * media_liga),
                (contra + fictic * media_liga) / ((peso + fictic) * media_liga), mc, mf)
    peso = np.where(peso > 0, peso, 1.0)
    return pro / peso / media_liga, contra / peso / media_liga, mc, mf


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
    print("Jogos por temporada:", {int(s): len(v) for s, v in por_temporada.items()})

    # notas[config] = lista de (temporada, posição do jogo na temporada, log-placar, log-resultado, rps)
    notas = {cfg: [] for cfg in CONFIGS}
    for s in sorted(por_temporada):
        if s - 1 not in por_temporada:
            continue                                   # a primeira temporada não tem passado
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
                    if s - k in por_temporada:
                        idx.append(por_temporada[s - k])
                        pesos.append(np.full(len(por_temporada[s - k]), w ** k))
                ii, ww = np.concatenate(idx), np.concatenate(pesos)
                at, de, mc, mf = forcas(T, c[ii], f[ii], x[ii], y[ii], ww)
                lam = at[c[te]] * de[f[te]] * mc
                mu = at[f[te]] * de[c[te]] * mf
                P = m.tabela_placares(lam, mu, RHO)
                for j, i in enumerate(te):
                    pos = int(np.searchsorted(idx_s, i))
                    notas[cfg].append((s, pos, *m.notas_do_jogo(P[j], x[i], y[i])))

    notas = {k: np.array(v) for k, v in notas.items()}
    base = notas[CONFIGS[0]]
    n = len(base)
    temporadas = sorted(set(base[:, 0].astype(int)))
    print(f"\n{n} jogos previstos em {len(temporadas)} temporadas "
          f"({temporadas[0]} a {temporadas[-1]}). Diferença pareada vs. 'só a temporada corrente'.")
    print("dif. log-placar: positivo = melhor | dif. RPS: negativo = melhor | ± erro padrão\n")
    print(f"{'passado usado':<24}{'log-placar':>11}{'RPS':>8}{'dif. log-placar':>19}{'dif. RPS':>19}{'temp. melhores':>16}")
    resumo = {}
    for cfg in CONFIGS:
        v = notas[cfg]
        d_ls, d_rps = v[:, 2] - base[:, 2], v[:, 4] - base[:, 4]
        vitorias = sum(1 for s in temporadas
                       if (d_ls[base[:, 0] == s]).mean() > 0)
        w, K = cfg
        nome = "nenhum (modelo atual)" if K == 0 else f"{K} temp. anterior(es), w={w}"
        if K == 0:
            dl = dr = vit = "-"
        else:
            dl = f"{d_ls.mean():+.4f} ± {d_ls.std(ddof=1) / np.sqrt(n):.4f}"
            dr = f"{d_rps.mean():+.4f} ± {d_rps.std(ddof=1) / np.sqrt(n):.4f}"
            vit = f"{vitorias} de {len(temporadas)}"
            resumo[cfg] = d_ls.mean()
        print(f"{nome:<24}{v[:, 2].mean():>11.4f}{v[:, 4].mean():>8.4f}{dl:>19}{dr:>19}{vit:>16}")

    melhor = max(resumo, key=resumo.get)
    v = notas[melhor]
    d_ls, d_rps = v[:, 2] - base[:, 2], v[:, 4] - base[:, 4]
    print(f"\nPor temporada, melhor configuração ({melhor[1]} temp., w={melhor[0]}):")
    print(f"{'temporada':<12}{'nota':<10}{'jogos':>7}{'dif. log-placar':>18}{'dif. RPS':>12}")
    for s in temporadas:
        mask = base[:, 0] == s
        print(f"{s:<12}{ATIPICAS.get(s, ''):<10}{mask.sum():>7}{d_ls[mask].mean():>+18.4f}{d_rps[mask].mean():>+12.4f}")

    normais = np.array([ATIPICAS.get(int(s)) is None for s in base[:, 0]])
    print(f"\nSó temporadas 'normais' (sem Copa/pandemia): dif. log-placar "
          f"{d_ls[normais].mean():+.4f} ± {d_ls[normais].std(ddof=1) / np.sqrt(normais.sum()):.4f} "
          f"({normais.sum()} jogos) | atípicas: {d_ls[~normais].mean():+.4f} ± "
          f"{d_ls[~normais].std(ddof=1) / np.sqrt((~normais).sum()):.4f} ({(~normais).sum()} jogos)")
    pos = base[:, 1]
    for nome, mask in (("jogos 100 a 190 da temporada (início)", pos < 190), ("jogos 190 em diante (fim)", pos >= 190)):
        print(f"{nome:<40} dif. log-placar {d_ls[mask].mean():+.4f} ± {d_ls[mask].std(ddof=1) / np.sqrt(mask.sum()):.4f}")

    simular_2026(df, times, indice, T, c, f, x, y, por_temporada, melhor)


def simular_2026(df, times, indice, T, c, f, x, y, por_temporada, melhor):
    """Simulação do restante de 2026: força só de 2026 vs. 2026 + temporadas anteriores (melhor config)."""
    s = 2026
    jogos = df[df["temporada"] == s].reset_index(drop=True)
    times26 = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
    indice26 = {t: i for i, t in enumerate(times26)}
    ids = [indice[t] for t in times26]
    w, K = melhor
    resultados = {}
    for nome, (ww, KK) in (("só 2026", (0.0, 0)), (f"2026 + {K} anteriores (w={w})", (w, K))):
        idx, pesos = [por_temporada[s]], [np.ones(len(por_temporada[s]))]
        for k in range(1, KK + 1):
            idx.append(por_temporada[s - k])
            pesos.append(np.full(len(por_temporada[s - k]), ww ** k))
        ii, wt = np.concatenate(idx), np.concatenate(pesos)
        at, de, mc, mf = forcas(T, c[ii], f[ii], x[ii], y[ii], wt)
        a, b, h = np.log(at[ids] * mf), np.log(de[ids]), np.log(mc / mf)
        resultados[nome] = m.simular(jogos, times26, indice26, a, b, h, RHO, imprimir=False)

    nomes = list(resultados)
    print("\nEfeito na simulação de 2026 (100 mil simulações cada):\n")
    z4 = pd.DataFrame({k: v["z4"] for k, v in resultados.items()})
    z4.insert(0, "pts_hoje", resultados[nomes[0]]["pts_hoje"])
    z4 = z4.sort_values(nomes[0], ascending=False).head(10)
    print("Rebaixamento (Z4):")
    print(z4.to_string(formatters={k: "{:.1%}".format for k in z4.columns[1:]}))
    tit = pd.DataFrame({k: v["titulo"] for k, v in resultados.items()}).loc[["Flamengo RJ", "Palmeiras"]]
    print("\nTítulo:")
    print(tit.to_string(formatters={k: "{:.1%}".format for k in tit.columns}))


if __name__ == "__main__":
    main()
