"""
Nível do mando de campo calculado com a temporada atual (em vez da média ponderada de 4 temporadas).

O modelo usa, para a liga inteira, a média de gols do mandante (mc) e do visitante (mf) ponderada pelas
temporadas (1; 0,5; 0,25; 0,125): em 2026, 1,509 e 1,076. Mas essas médias mudam muito de ano para ano
(visitante de 0,79 em 2018 a 1,13 em 2026) e a temporada atual está em 1,54 e 1,13. Teste: calcular mc e mf (ou só a
razão casa/fora) com os jogos da temporada atual, misturados com a média ponderada de K jogos fictícios.

VARIANTES (ataque e defesa não mudam: encolhimento de 10 jogos fictícios, 3 temporadas anteriores com peso 0,5^k, rho = 0):
    base         mc e mf como hoje (média ponderada de 4 temporadas)
    nm_K         mc e mf (nível de gols E mando) = (gols da temporada atual + K x média ponderada) / (jogos + K);
                 K = 0 usa só a temporada atual (o backtest só avalia do 100º jogo em diante, então há 100+ jogos)
    sm_K         só o mando: a razão casa/fora vem da temporada atual (misturada com K jogos fictícios) e o nível
                 total de gols (mc + mf) continua o da média ponderada

Walk-forward (cada data só com jogos anteriores), avaliação a partir do 100º jogo de cada temporada, 2013-2026.
Diferença pareada vs. base em log-placar, log V/E/D e RPS, ± erro padrão por jogo [agrupado por temporada].
Também: só o fim de campeonato (jogo 300+) e o Z4 de 2026 (1.000.000 simulações, mesmos sorteios).

Como rodar:
    python experimentos/nivel_do_mando.py
    python experimentos/nivel_do_mando.py --simulacoes 200000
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

JOGOS_FICTICIOS = 10
KS = [0, 50, 100, 200]
FOCO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]


def argumento(nome, padrao):
    return type(padrao)(sys.argv[sys.argv.index(nome) + 1]) if nome in sys.argv else padrao


def medias(tipo, K, mc0, mf0, soma_c, soma_f, n_atual):
    """mc e mf da variante (tipo 'base', 'nm' ou 'sm') com as somas de gols da temporada atual."""
    if tipo == "base":
        return mc0, mf0
    mc = (soma_c + K * mc0) / (n_atual + K)
    mf = (soma_f + K * mf0) / (n_atual + K)
    if tipo == "nm":
        return mc, mf
    ml0 = (mc0 + mf0) / 2                      # só a razão casa/fora muda; o nível total fica o da média ponderada
    r = mc / mf
    return 2 * ml0 * r / (1 + r), 2 * ml0 / (1 + r)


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

    variantes = [("base", 0)] + [("nm", K) for K in KS] + [("sm", K) for K in KS]
    nome = lambda v: "base" if v[0] == "base" else f"{v[0]}_K{v[1]}"
    notas = {nome(v): [] for v in variantes}
    linhas = []
    mando_medio = {nome(v): [] for v in variantes}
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
            a, dd, mc0, mf0 = ajustar("razao", JOGOS_FICTICIOS, c[ii], f[ii], x[ii], y[ii], ww, T)
            soma_c, soma_f, n_atual = x[atual].sum(), y[atual].sum(), len(atual)
            for v in variantes:
                mc, mf = medias(v[0], v[1], mc0, mf0, soma_c, soma_f, n_atual)
                notas[nome(v)].append(notas0(a[c[te]] * dd[f[te]] * mc, a[f[te]] * dd[c[te]] * mf, x[te], y[te]))
                mando_medio[nome(v)].append((s, mc, mf))
            linhas.append(te)
    linhas = np.concatenate(linhas)
    res = {k: np.vstack(v) for k, v in notas.items()}
    grupos, posj = temporada[linhas], pos[linhas]
    N = len(linhas)
    temps = np.unique(grupos)
    base = res["base"]
    print(f"{len(df)} jogos; avaliados: {N} (a partir do 100º jogo, 2013-2026); rho = 0; encolhimento de {JOGOS_FICTICIOS} jogos")
    print(f"base: log-placar {base[:, 0].mean():.4f} | log V/E/D {base[:, 1].mean():.4f} | RPS {base[:, 2].mean():.4f}")

    def linha(rotulo, r, mask):
        n = mask.sum()
        txt = []
        for col in (0, 1, 2):
            dd = r[mask, col] - base[mask, col]
            ep = mt.ep_agrupado(dd, grupos[mask])
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(n):.5f} [{ep:.5f}]")
        us = np.unique(grupos[mask])
        dp = r[mask, 0] - base[mask, 0]
        dv = r[mask, 1] - base[mask, 1]
        print(f"   {rotulo:<10}{txt[0]:>32}{txt[1]:>32}{txt[2]:>32}"
              f"{f'{sum(dp[grupos[mask] == s].mean() > 0 for s in us)}/{len(us)}':>8}"
              f"{f'{sum(dv[grupos[mask] == s].mean() > 0 for s in us)}/{len(us)}':>8}")

    cab = f"   {'variante':<10}{'dif. log-placar':>32}{'dif. log V/E/D':>32}{'dif. RPS':>32}{'plac.':>8}{'VED':>8}"
    for titulo, mask in (("TODOS OS JOGOS", np.ones(N, bool)), ("SÓ O FIM DE CAMPEONATO (jogo 300+)", posj >= 300)):
        print(f"\n{titulo} (n = {mask.sum()}): diferença vs. base (log: + = melhor; RPS: - = melhor)")
        print(cab)
        for v in variantes[1:]:
            linha(nome(v), res[nome(v)], mask)

    # mando (razão mc/mf) usado em cada variante, por temporada (valor médio das datas avaliadas)
    print("\nMANDO USADO (média de gols do mandante / do visitante, média das datas avaliadas de cada temporada)")
    print(f"   {'temp.':<7}" + "".join(f"{n_:>16}" for n_ in ("base", "nm_K0", "nm_K100", "sm_K0", "sm_K100")) + f"{'real da temp. (casa/fora)':>30}")
    for s in temps:
        lin = f"   {s:<7}"
        for n_ in ("base", "nm_K0", "nm_K100", "sm_K0", "sm_K100"):
            val = np.array([(mc, mf) for (ss, mc, mf) in mando_medio[n_] if ss == s])
            lin += f"{val[:, 0].mean():>8.3f}/{val[:, 1].mean():<7.3f}"
        idx_s = por_temp[s]
        lin += f"{x[idx_s].mean():>16.3f}/{y[idx_s].mean():<12.3f}"
        print(lin)

    # --------------------------- Z4 de 2026 ---------------------------
    sel26 = temporada >= 2023
    w26 = 0.5 ** (2026 - temporada[sel26])
    ii26 = np.where(sel26)[0]
    a26, d26, mc0, mf0 = ajustar("razao", JOGOS_FICTICIOS, c[ii26], f[ii26], x[ii26], y[ii26], w26, T)
    atual26 = por_temp[2026]
    soma_c, soma_f, n_atual = x[atual26].sum(), y[atual26].sum(), len(atual26)
    sim_vars = [("base", 0), ("nm", 0), ("nm", 100), ("sm", 0), ("sm", 100)]
    print(f"\nZ4 DE 2026: {n_sim:,} simulações por variante (mesmos sorteios)".replace(",", "."))
    times = sorted(set(df.loc[df["temporada"] == 2026, "mandante"]) | set(df.loc[df["temporada"] == 2026, "visitante"]))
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
    z4, tit, nomes = [], [], []
    for v in sim_vars:
        mc, mf = medias(v[0], v[1], mc0, mf0, soma_c, soma_f, n_atual)
        nomes.append(f"{nome(v)} ({mc:.2f}/{mf:.2f})")
        P = ce.tabela(a26[ch] * d26[cv] * mc, a26[cv] * d26[ch] * mf, 0.0, 1.0).reshape(J, -1)
        cont, _ = ce.simular_2026(P, rc, rf, base_tab, T20, n_sim)
        z4.append(cont[:, T20 - 4:].sum(axis=1) / n_sim)
        tit.append(cont[:, 0] / n_sim)
    print(f"   {'time':<16}" + "".join(f"{n_:>20}" for n_ in nomes))
    for i in np.argsort(-z4[0]):
        if max(zz[i] for zz in z4) < 0.0005:
            continue
        print(f"   {times[i] + (' *' if times[i] in FOCO else ''):<16}" + "".join(f"{zz[i] * 100:>20.1f}" for zz in z4))
    print("   Título: " + " | ".join(f"{times[i]} " + "/".join(f"{e[i] * 100:.1f}" for e in tit) for i in np.argsort(-tit[0])[:2]))
    print("   Maior mudança absoluta no Z4 vs. base: " + " | ".join(
        f"{nomes[k].split()[0]} {np.abs(z4[k] - z4[0]).max() * 100:.1f} pp" for k in range(1, len(sim_vars))))


if __name__ == "__main__":
    main()
