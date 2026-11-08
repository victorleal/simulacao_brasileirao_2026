"""
Ajuste por máxima verossimilhança com encolhimento (ataque e defesa ajustados pelos adversários).

ATALHO (modelo atual): ataque = gols marcados ÷ jogos ÷ média da liga, time a time, sem olhar quem foi o
adversário.

AJUSTE (aqui): modelo de Poisson multiplicativo, com todos os times ao mesmo tempo,
    gols do mandante ~ Poisson(ataque[mandante] x defesa[visitante] x h_casa)
    gols do visitante ~ Poisson(ataque[visitante] x defesa[mandante] x h_fora)
estimado por máxima verossimilhança, com o mesmo peso dos jogos do modelo final (1 na temporada atual,
0,5^k nas 3 anteriores). Cada gol é "creditado" ao ataque do time e à defesa do adversário em proporção
ao que o modelo esperava de cada um, repetindo até convergir (iteração alternada; cada passo é o máximo
exato da verossimilhança de Poisson com o outro lado fixo).

ENCOLHIMENTO: cada time ganha TAU jogos fictícios com ataque e defesa iguais à média da liga (1,00):
    ataque = (gols marcados + TAU x média) / (gols esperados pelo adversário + TAU x média)
TAU = 0 é a máxima verossimilhança pura; TAU grande = todos os times iguais. Corresponde a uma penalização
(prior gama) que puxa as forças para 1 quando há pouca informação.

CONFIGURAÇÕES (todas com rho = 0, walk-forward: cada data só com jogos anteriores, 3 temporadas anteriores
com peso 0,5^k, avaliação a partir do 100º jogo de cada temporada, 2013-2026):
    base            atalho atual
    razao_tauN      atalho com N jogos fictícios (só encolhimento, sem ajustar pelo adversário)
    mle_tauN        máxima verossimilhança com N jogos fictícios (ajuste do adversário + encolhimento)

Métricas: log-placar, log V/E/D, RPS; diferença pareada vs. base ± erro padrão por jogo [agrupado por
temporada], e o número de temporadas em que melhora. Também só os jogos a partir do 300º da temporada
(fim de campeonato) e o TAU escolhido só com temporadas anteriores. Por fim, o Z4 de 2026 (1.000.000
simulações por variante, mesmos sorteios).

Como rodar:
    python experimentos/ajuste_encolhido.py                      # 1.000.000 simulações
    python experimentos/ajuste_encolhido.py --simulacoes 200000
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

TAUS_RAZAO = [3, 6, 10]
TAUS_MLE = [0, 3, 6, 10, 25]
ITERACOES = 60
PRIMEIRA_SELECAO = 2016
FOCO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]


def argumento(nome, padrao):
    return type(padrao)(sys.argv[sys.argv.index(nome) + 1]) if nome in sys.argv else padrao


def ajustar(tipo, tau, c, f, x, y, w, T, prior_a=None, prior_d=None):
    """
    Devolve (ataque, defesa, h_casa, h_fora). tipo = 'razao' (atalho) ou 'mle'.
    tau pode ser um número ou um vetor (um valor por time); prior_a/prior_d = ataque/defesa para onde cada time
    é puxado (padrão: 1,00 = média da liga).
    """
    mc, mf = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    ml = (mc + mf) / 2
    pa = 1.0 if prior_a is None else prior_a
    pdf = 1.0 if prior_d is None else prior_d
    b = lambda idx, v: np.bincount(idx, w * v, T)
    gp, gc = b(c, x) + b(f, y), b(c, y) + b(f, x)
    n = b(c, np.ones(len(x))) + b(f, np.ones(len(x)))
    a = (gp + tau * ml * pa) / ((n + tau) * ml)
    d = (gc + tau * ml * pdf) / ((n + tau) * ml)
    if tipo == "razao":
        return a, d, mc, mf
    hc, hf = mc, mf
    for _ in range(ITERACOES):
        a = (gp + tau * ml * pa) / (b(c, d[f] * hc) + b(f, d[c] * hf) + tau * ml)
        d = (gc + tau * ml * pdf) / (b(f, a[c] * hc) + b(c, a[f] * hf) + tau * ml)
        hc = (w * x).sum() / (w * a[c] * d[f]).sum()
        hf = (w * y).sum() / (w * a[f] * d[c]).sum()
    return a, d, hc, hf


def notas0(lam, mu, xx, yy):
    P = m.tabela_placares(lam, mu, 0.0)
    return np.array([m.notas_do_jogo(P[j], xx[j], yy[j]) for j in range(len(xx))])


def main():
    n_sim = argumento("--simulacoes", 1_000_000)
    df = mt.carregar()
    t26 = df[df["temporada"] == 2026]
    extra = complemento_espn.jogos_faltantes(set(zip(t26["mandante"], t26["visitante"])))
    if extra:
        df = pd.concat([df, pd.DataFrame({
            "temporada": 2026, "data": [pd.Timestamp(f"{j['data']:%Y-%m-%d}") for j in extra],
            "mandante": [j["mandante"] for j in extra], "visitante": [j["visitante"] for j in extra],
            "gols_mandante": [j["gols_mandante"] for j in extra],
            "gols_visitante": [j["gols_visitante"] for j in extra],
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

    configs = [("base", 0)] + [("razao", t) for t in TAUS_RAZAO] + [("mle", t) for t in TAUS_MLE]
    nome = lambda cf: "base" if cf[0] == "base" else f"{cf[0]}_tau{cf[1]}"
    notas = {nome(cf): [] for cf in configs}
    linhas, posicoes = [], []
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
            for cf in configs:
                tipo = "razao" if cf[0] == "base" else cf[0]
                a, dd, hc, hf = ajustar(tipo, cf[1], c[ii], f[ii], x[ii], y[ii], ww, T)
                notas[nome(cf)].append(notas0(a[c[te]] * dd[f[te]] * hc, a[f[te]] * dd[c[te]] * hf, x[te], y[te]))
            linhas.append(te)
        print(f"  temporada {s} ok", flush=True)
    linhas = np.concatenate(linhas)
    res = {k: np.vstack(v) for k, v in notas.items()}
    grupos, posj = temporada[linhas], pos[linhas]
    N = len(linhas)
    temps = np.unique(grupos)
    base = res["base"]
    print(f"\n{len(df)} jogos (2012-2026); avaliados: {N} (a partir do 100º jogo, 2013-2026); rho = 0; "
          f"3 temporadas anteriores com peso 0,5^k")
    print(f"base: log-placar {base[:, 0].mean():.4f} | log-resultado {base[:, 1].mean():.4f} | RPS {base[:, 2].mean():.4f}")

    def linha(rotulo, r, mask=None):
        mk = np.ones(N, bool) if mask is None else mask
        n = mk.sum()
        txt = []
        for col in (0, 1, 2):
            dd = r[mk, col] - base[mk, col]
            ep = mt.ep_agrupado(dd, grupos[mk])
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(n):.5f} [{ep:.5f}]")
        dd = r[mk, 0] - base[mk, 0]
        ddv = r[mk, 1] - base[mk, 1]
        us = np.unique(grupos[mk])
        mel = sum(dd[grupos[mk] == s].mean() > 0 for s in us)
        melv = sum(ddv[grupos[mk] == s].mean() > 0 for s in us)
        print(f"   {rotulo:<14}{txt[0]:>32}{txt[1]:>32}{txt[2]:>32}{f'{mel}/{len(us)}':>8}{f'{melv}/{len(us)}':>8}")

    cab = (f"   {'config':<14}{'dif. log-placar':>32}{'dif. log V/E/D':>32}{'dif. RPS':>32}"
           f"{'plac.':>8}{'VED':>8}")
    print("\n1. BACKTEST: diferença vs. base (log: + = melhor; RPS: - = melhor); ± EP por jogo [EP por temporada];"
          "\n   as duas últimas colunas = temporadas em que melhora (log-placar, log V/E/D)")
    print(cab)
    for cf in configs[1:]:
        linha(nome(cf), res[nome(cf)])
    print(f"\n2. SÓ O FIM DE CAMPEONATO (jogos a partir do 300º da temporada; n = {(posj >= 300).sum()})")
    print(cab)
    for cf in configs[1:]:
        linha(nome(cf), res[nome(cf)], posj >= 300)

    print(f"\n3. TAU ESCOLHIDO SÓ COM TEMPORADAS ANTERIORES (a partir de {PRIMEIRA_SELECAO}; critério: log-placar acumulado)")
    for tipo, taus in (("mle", TAUS_MLE), ("razao", TAUS_RAZAO)):
        sel_res = np.zeros_like(base)
        usados = np.zeros(N, bool)
        escolhas = {}
        for s in temps:
            if s < PRIMEIRA_SELECAO:
                continue
            ant = grupos < s
            melhor = max(taus, key=lambda t: res[f"{tipo}_tau{t}"][ant, 0].mean())
            mk = grupos == s
            sel_res[mk] = res[f"{tipo}_tau{melhor}"][mk]
            usados |= mk
            escolhas[s] = melhor
        print(f"   {tipo}: " + ", ".join(f"{s}:{t}" for s, t in escolhas.items()))
        linha(f"{tipo} (auto)", sel_res, usados)

    # --------------------------- forças e Z4 de 2026 ---------------------------
    sel26 = temporada >= 2023
    w26 = 0.5 ** (2026 - temporada[sel26])
    ii26 = np.where(sel26)[0]
    melhor_placar = max(TAUS_MLE, key=lambda t: res[f"mle_tau{t}"][:, 0].mean())
    melhor_ved = max(TAUS_MLE, key=lambda t: res[f"mle_tau{t}"][:, 1].mean())
    variantes = [("base", "razao", 0), ("razao_tau6", "razao", 6), (f"mle_tau{melhor_placar}", "mle", melhor_placar)]
    if melhor_ved not in (melhor_placar,):
        variantes.append((f"mle_tau{melhor_ved}", "mle", melhor_ved))
    if 6 not in (melhor_placar, melhor_ved):
        variantes.append(("mle_tau6", "mle", 6))
    times = sorted(set(df.loc[df["temporada"] == 2026, "mandante"]) | set(df.loc[df["temporada"] == 2026, "visitante"]))
    T20 = len(times)
    idx20 = {t: i for i, t in enumerate(times)}
    forcas = {nm: ajustar(tp, ta, c[ii26], f[ii26], x[ii26], y[ii26], w26, T) for nm, tp, ta in variantes}

    print("\n4. FORÇAS HOJE (ataque / defesa) — base vs. melhor MLE")
    nb, nm = variantes[0][0], variantes[2][0]
    print(f"   {'time':<16}{'ataque base':>12}{'ataque ' + nm:>20}{'defesa base':>13}{'defesa ' + nm:>20}")
    for t in sorted(times, key=lambda t: -forcas[nb][0][indice[t]]):
        i = indice[t]
        print(f"   {t + (' *' if t in FOCO else ''):<16}{forcas[nb][0][i]:>12.3f}{forcas[nm][0][i]:>20.3f}"
              f"{forcas[nb][1][i]:>13.3f}{forcas[nm][1][i]:>20.3f}")

    jogados = set(zip(df.loc[df["temporada"] == 2026, "mandante"], df.loc[df["temporada"] == 2026, "visitante"]))
    restantes = [(a, b) for a, b in itertools.permutations(times, 2) if (a, b) not in jogados]
    J = len(restantes)
    rc = np.array([idx20[a] for a, _ in restantes])
    rf = np.array([idx20[b] for _, b in restantes])
    ch = np.array([indice[a] for a, _ in restantes])
    cv = np.array([indice[b] for _, b in restantes])
    t26 = df[df["temporada"] == 2026]
    pts, vit, gp, gcn = (np.zeros(T20) for _ in range(4))
    for _, j in t26.iterrows():
        for t, pro, con in ((j["mandante"], j["gols_mandante"], j["gols_visitante"]),
                            (j["visitante"], j["gols_visitante"], j["gols_mandante"])):
            i = idx20[t]
            gp[i] += pro
            gcn[i] += con
            pts[i] += 3 if pro > con else 1 if pro == con else 0
            vit[i] += pro > con
    base_tab = {"pts": pts, "vit": vit, "gp": gp, "gc": gcn}

    print(f"\n5. Z4 DE 2026: {n_sim:,} simulações por variante (mesmos sorteios)".replace(",", "."))
    z4, tit = [], []
    for nome_v, tp, ta in variantes:
        a, dd, hc, hf = forcas[nome_v]
        P = ce.tabela(a[ch] * dd[cv] * hc, a[cv] * dd[ch] * hf, 0.0, 1.0).reshape(J, -1)
        cont, _ = ce.simular_2026(P, rc, rf, base_tab, T20, n_sim)
        z4.append(cont[:, T20 - 4:].sum(axis=1) / n_sim)
        tit.append(cont[:, 0] / n_sim)
    print(f"   {'time':<16}" + "".join(f"{v[0]:>14}" for v in variantes) + f"{'melhor-base':>14}")
    for i in np.argsort(-z4[0]):
        if max(zz[i] for zz in z4) < 0.0005:
            continue
        print(f"   {times[i] + (' *' if times[i] in FOCO else ''):<16}" + "".join(f"{zz[i] * 100:>14.1f}" for zz in z4)
              + f"{(z4[2][i] - z4[0][i]) * 100:>+14.1f}")
    print("   Título: " + " | ".join(f"{times[i]} " + "/".join(f"{e[i] * 100:.1f}" for e in tit)
                                    for i in np.argsort(-tit[0])[:2]))
    print("   Maior mudança absoluta no Z4 vs. base: " + " | ".join(
        f"{variantes[k][0]} {np.abs(z4[k] - z4[0]).max() * 100:.1f} pp" for k in range(1, len(variantes))))


if __name__ == "__main__":
    main()
