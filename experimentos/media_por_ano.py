"""
Média de gols de cada ano: cada temporada normalizada pela sua própria média da liga.

Hoje, ataque e defesa = (gols ponderados das 4 temporadas) ÷ (jogos ponderados) ÷ (média ponderada da liga), ou seja, os
gols de 2023, 2024, 2025 e 2026 são somados "no bruto" e divididos por UMA média misturada. Mas o nível de gols muda de
ano para ano (mandante de 1,27 em 2021 a 1,54 em 2026): um time que marcou 1,4 gol/jogo numa temporada de 1,27 de média
é mais forte do que um que marcou os mesmos 1,4 numa de 1,54.

Teste: cada gol é dividido pela média DA TEMPORADA em que foi marcado, antes de ponderar as temporadas.

VARIANTES (todas com 10 jogos fictícios de encolhimento, 3 temporadas anteriores com peso 0,5^k, rho = 0):
    base                  como hoje
    ml_pond / ml_cur      cada gol dividido pelo nível total da liga na sua temporada ((mandante + visitante)/2)
    lado_pond / lado_cur  gols do mandante divididos pela média de mandante da temporada e gols do visitante pela média
                          de visitante da temporada (tira o mando dos dados antes de estimar ataque e defesa)
  O nível usado para prever (a escala que multiplica ataque x defesa):
    _pond  média ponderada das 4 temporadas (como hoje)
    _cur   média da temporada atual até a data, misturada com a média ponderada (100 jogos fictícios)
  (As médias das temporadas passadas são as da temporada inteira; a da atual, só dos jogos anteriores à data.)

Walk-forward (cada data só com jogos anteriores), avaliação do 100º jogo de cada temporada em diante, 2013-2026.
Diferença pareada vs. base ± erro padrão por jogo [agrupado por temporada]; também só o fim de campeonato (jogo 300+) e o
Z4 de 2026 (1.000.000 simulações por variante, mesmos sorteios).

Como rodar:
    python experimentos/media_por_ano.py
    python experimentos/media_por_ano.py --simulacoes 200000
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
import calibracao_empate as ce         # noqa: E402
from ajuste_encolhido import ajustar, notas0   # noqa: E402

TAU = 10
K_NIVEL = 100
VARIANTES = ["base", "ml_pond", "ml_cur", "lado_pond", "lado_cur"]
FOCO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]


def argumento(nome, padrao):
    return type(padrao)(sys.argv[sys.argv.index(nome) + 1]) if nome in sys.argv else padrao


def forcas_por_ano(c, f, x, y, w, T, nc, nf, tau=TAU):
    """Ataque e defesa com cada gol normalizado: x / nc (gols do mandante) e y / nf (gols do visitante)."""
    xn, yn = x / nc, y / nf
    b = lambda idx, v: np.bincount(idx, w * v, T)
    pro, contra = b(c, xn) + b(f, yn), b(c, yn) + b(f, xn)
    n = b(c, np.ones(len(x))) + b(f, np.ones(len(x)))
    return (pro + tau) / (n + tau), (contra + tau) / (n + tau)


def forcas_variante(var, c, f, x, y, w, T, temp, medias_temp, mc_w, mf_w, soma_c, soma_f, n_atual):
    """(ataque, defesa, mc, mf) da variante; medias_temp[s] = (mc_s, mf_s); temp = temporada de cada jogo."""
    if var == "base":
        a, d, mc, mf = ajustar("razao", TAU, c, f, x, y, w, T)
        return a, d, mc, mf
    mcs = np.array([medias_temp[s][0] for s in temp])
    mfs = np.array([medias_temp[s][1] for s in temp])
    if var.startswith("ml"):
        nc = nf = (mcs + mfs) / 2
    else:
        nc, nf = mcs, mfs
    a, d = forcas_por_ano(c, f, x, y, w, T, nc, nf)
    if var.endswith("_pond"):
        return a, d, mc_w, mf_w
    return a, d, (soma_c + K_NIVEL * mc_w) / (n_atual + K_NIVEL), (soma_f + K_NIVEL * mf_w) / (n_atual + K_NIVEL)


def main():
    n_sim = argumento("--simulacoes", 1_000_000)
    df = mt.carregar()
    t26 = df[df["temporada"] == 2026]
    extra = complemento_espn.jogos_faltantes(set(zip(t26["mandante"], t26["visitante"])))
    if extra:
        df = pd.concat([df, pd.DataFrame({
            "temporada": 2026, "data": [pd.Timestamp(f"{j['data']:%Y-%m-%d}") for j in extra],
            "mandante": [j["mandante"] for j in extra], "visitante": [j["visitante"] for j in extra],
            "gols_mandante": [j["gols_mandante"] for j in extra], "gols_visitante": [j["gols_visitante"] for j in extra],
            "oddH": np.nan, "oddD": np.nan, "oddA": np.nan})], ignore_index=True)
        df = df.sort_values(["temporada", "data"], kind="stable").reset_index(drop=True)

    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    T = len(clubes)
    indice = {t: i for i, t in enumerate(clubes)}
    c = df["mandante"].map(indice).to_numpy()
    f = df["visitante"].map(indice).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    temporada, data = df["temporada"].to_numpy(), df["data"].to_numpy()
    por_temp = {s: np.where(temporada == s)[0] for s in np.unique(temporada)}
    pos = np.zeros(len(df), dtype=int)
    for s, idx in por_temp.items():
        for d in np.unique(data[idx]):
            pos[idx[data[idx] == d]] = (data[idx] < d).sum()
    avaliar = (pos >= mt.MIN_JOGOS_AVALIAR) & (temporada >= mt.PRIMEIRA_AVALIADA)
    medias_completas = {s: (x[i].mean(), y[i].mean()) for s, i in por_temp.items()}

    notas = {v: [] for v in VARIANTES}
    linhas = []
    for s in range(mt.PRIMEIRA_AVALIADA, temporada.max() + 1):
        idx_s = np.where((temporada == s) & avaliar)[0]
        for d in np.unique(data[idx_s]):
            te = idx_s[data[idx_s] == d]
            atual = por_temp[s][data[por_temp[s]] < d]
            idx, pesos = [atual], [np.ones(len(atual))]
            for k in range(1, mt.K_TEMPORADAS + 1):
                if s - k in por_temp:
                    idx.append(por_temp[s - k])
                    pesos.append(np.full(len(por_temp[s - k]), mt.PESO ** k))
            ii, ww = np.concatenate(idx), np.concatenate(pesos)
            medias_temp = {sp: medias_completas[sp] for sp in set(temporada[ii]) if sp != s}
            medias_temp[s] = (x[atual].mean(), y[atual].mean())          # temporada atual: só até a data
            mc_w, mf_w = (ww * x[ii]).sum() / ww.sum(), (ww * y[ii]).sum() / ww.sum()
            soma_c, soma_f, n_atual = x[atual].sum(), y[atual].sum(), len(atual)
            for v in VARIANTES:
                a, dd, mc, mf = forcas_variante(v, c[ii], f[ii], x[ii], y[ii], ww, T, temporada[ii], medias_temp,
                                                mc_w, mf_w, soma_c, soma_f, n_atual)
                notas[v].append(notas0(a[c[te]] * dd[f[te]] * mc, a[f[te]] * dd[c[te]] * mf, x[te], y[te]))
            linhas.append(te)
    linhas = np.concatenate(linhas)
    res = {k: np.vstack(v) for k, v in notas.items()}
    grupos, posj = temporada[linhas], pos[linhas]
    N = len(linhas)
    base = res["base"]
    print(f"{len(df)} jogos; avaliados: {N} (a partir do 100º jogo, 2013-2026); rho = 0; encolhimento de {TAU} jogos")
    print(f"base: log-placar {base[:, 0].mean():.4f} | log V/E/D {base[:, 1].mean():.4f} | RPS {base[:, 2].mean():.4f}")

    def linha(rotulo, r, mask):
        n = mask.sum()
        txt = []
        for col in (0, 1, 2):
            dd = r[mask, col] - base[mask, col]
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(n):.5f} [{mt.ep_agrupado(dd, grupos[mask]):.5f}]")
        us = np.unique(grupos[mask])
        dp, dv = r[mask, 0] - base[mask, 0], r[mask, 1] - base[mask, 1]
        print(f"   {rotulo:<11}{txt[0]:>32}{txt[1]:>32}{txt[2]:>32}"
              f"{f'{sum(dp[grupos[mask] == s].mean() > 0 for s in us)}/{len(us)}':>8}"
              f"{f'{sum(dv[grupos[mask] == s].mean() > 0 for s in us)}/{len(us)}':>8}")

    cab = f"   {'variante':<11}{'dif. log-placar':>32}{'dif. log V/E/D':>32}{'dif. RPS':>32}{'plac.':>8}{'VED':>8}"
    for titulo, mask in (("TODOS OS JOGOS", np.ones(N, bool)), ("SÓ O FIM DE CAMPEONATO (jogo 300+)", posj >= 300)):
        print(f"\n{titulo} (n = {mask.sum()}): diferença vs. base (log: + = melhor; RPS: - = melhor)")
        print(cab)
        for v in VARIANTES[1:]:
            linha(v, res[v], mask)

    # --------------------------- 2026 ---------------------------
    sel26 = temporada >= 2023
    ii26 = np.where(sel26)[0]
    w26 = 0.5 ** (2026 - temporada[sel26])
    atual26 = por_temp[2026]
    medias_temp = {sp: medias_completas[sp] for sp in (2023, 2024, 2025)}
    medias_temp[2026] = (x[atual26].mean(), y[atual26].mean())
    mc_w, mf_w = (w26 * x[ii26]).sum() / w26.sum(), (w26 * y[ii26]).sum() / w26.sum()
    soma_c, soma_f, n_atual = x[atual26].sum(), y[atual26].sum(), len(atual26)
    print("\nMÉDIAS DE GOLS (mandante / visitante) POR TEMPORADA: " + " | ".join(
        f"{s}: {medias_completas[s][0]:.2f}/{medias_completas[s][1]:.2f}" for s in (2023, 2024, 2025, 2026)) +
        f" | ponderada: {mc_w:.3f}/{mf_w:.3f}")
    forc = {v: forcas_variante(v, c[ii26], f[ii26], x[ii26], y[ii26], w26, T, temporada[ii26], medias_temp,
                               mc_w, mf_w, soma_c, soma_f, n_atual) for v in VARIANTES}
    times = sorted(set(df.loc[df["temporada"] == 2026, "mandante"]) | set(df.loc[df["temporada"] == 2026, "visitante"]))
    print("\nFORÇAS EM 2026 (ataque / defesa) e escala (mandante/visitante) de cada variante")
    print(f"   {'time':<16}" + "".join(f"{v:>16}" for v in VARIANTES))
    for t in FOCO + ["Remo", "Flamengo RJ", "Palmeiras"]:
        i = indice[t]
        print(f"   {t:<16}" + "".join(f"{forc[v][0][i]:>8.3f}/{forc[v][1][i]:<7.3f}" for v in VARIANTES))
    print(f"   {'escala mc/mf':<16}" + "".join(f"{forc[v][2]:>8.3f}/{forc[v][3]:<7.3f}" for v in VARIANTES))

    idx20 = {t: i for i, t in enumerate(times)}
    jogados = set(zip(df.loc[df["temporada"] == 2026, "mandante"], df.loc[df["temporada"] == 2026, "visitante"]))
    restantes = [(a, b) for a, b in itertools.permutations(times, 2) if (a, b) not in jogados]
    J, T20 = len(restantes), len(times)
    rc = np.array([idx20[a] for a, _ in restantes])
    rf = np.array([idx20[b] for _, b in restantes])
    ch = np.array([indice[a] for a, _ in restantes])
    cv = np.array([indice[b] for _, b in restantes])
    pts, vit, gp, gcn = (np.zeros(T20) for _ in range(4))
    for _, j in df[df["temporada"] == 2026].iterrows():
        for t, pro, con in ((j["mandante"], j["gols_mandante"], j["gols_visitante"]),
                            (j["visitante"], j["gols_visitante"], j["gols_mandante"])):
            i = idx20[t]
            gp[i] += pro
            gcn[i] += con
            pts[i] += 3 if pro > con else 1 if pro == con else 0
            vit[i] += pro > con
    base_tab = {"pts": pts, "vit": vit, "gp": gp, "gc": gcn}
    print(f"\nZ4 DE 2026: {n_sim:,} simulações por variante (mesmos sorteios)".replace(",", "."))
    z4, tit = [], []
    for v in VARIANTES:
        a, dd, mc, mf = forc[v]
        P = ce.tabela(a[ch] * dd[cv] * mc, a[cv] * dd[ch] * mf, 0.0, 1.0).reshape(J, -1)
        cont, _ = ce.simular_2026(P, rc, rf, base_tab, T20, n_sim)
        z4.append(cont[:, T20 - 4:].sum(axis=1) / n_sim)
        tit.append(cont[:, 0] / n_sim)
    print(f"   {'time':<16}" + "".join(f"{v:>12}" for v in VARIANTES))
    for i in np.argsort(-z4[0]):
        if max(zz[i] for zz in z4) < 0.0005:
            continue
        print(f"   {times[i] + (' *' if times[i] in FOCO else ''):<16}" + "".join(f"{zz[i] * 100:>12.1f}" for zz in z4))
    print("   Título: " + " | ".join(f"{times[i]} " + "/".join(f"{e[i] * 100:.1f}" for e in tit) for i in np.argsort(-tit[0])[:2]))
    print("   Maior mudança absoluta no Z4 vs. base: " + " | ".join(
        f"{VARIANTES[k]} {np.abs(z4[k] - z4[0]).max() * 100:.1f} pp" for k in range(1, len(VARIANTES))))


if __name__ == "__main__":
    main()
