"""
Times sem histórico na Série A (promovidos): o que fazer com eles?

Em 2026 o Remo não tem nenhum jogo de Série A em 2023-2025 (e a Chapecoense também não). O modelo atual dá
a eles só os jogos de 2026 (34 jogos, peso 1), sem nada que segure o ruído: 34 jogos dão cerca de ±15% de
erro só por sorte no ataque. Os outros times têm de 60 a 67 "jogos equivalentes".

DEFINIÇÃO: "novato" na temporada s = time sem nenhum jogo de Série A nas 3 temporadas anteriores (só definido
de 2015 em diante, quando o banco tem as 3 temporadas anteriores).

AJUSTES TESTADOS (todos com ρ = 0, walk-forward, 3 temporadas anteriores com peso 0,5^k, 2016-2026):
    base             atalho atual
    r10              encolhimento para a média da liga com 10 jogos fictícios, para todos os times
    r10_prior        igual, mas os novatos são puxados para o desempenho médio dos novatos de temporadas
                     passadas (ataque/defesa na 1ª temporada de cada novato, só com temporadas anteriores)
    r10_nov20        10 jogos fictícios para todos e 20 para os novatos (que têm menos informação)
    r10_nov20_prior  os dois: 20 jogos fictícios e o prior dos novatos
    r10_nov40_prior  idem com 40

Como os novatos são poucos, o resultado é medido separadamente nos jogos que envolvem pelo menos um novato
e nos demais (diferença pareada vs. base, ± erro padrão por jogo [agrupado por temporada]).

Parte final: forças e Z4 de 2026 (1.000.000 simulações por variante, mesmos sorteios).

Como rodar:
    python experimentos/promovidos.py
    python experimentos/promovidos.py --simulacoes 200000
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

PRIMEIRA_NOVATOS = 2015                # primeira temporada com 3 temporadas anteriores no banco
PRIMEIRA_AVALIADA = 2016               # precisa de pelo menos uma temporada de novatos para o prior
N0_PRIOR = 8                           # o prior dos novatos vale n/(n+N0_PRIOR) do desvio observado
VARIANTES = {                          # nome: (tau de todos, tau dos novatos, usa prior de novatos)
    "base": None,
    "r10": (10, 10, False),
    "r10_prior": (10, 10, True),
    "r10_nov20": (10, 20, False),
    "r10_nov20_prior": (10, 20, True),
    "r10_nov40_prior": (10, 40, True),
}
FOCO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]


def argumento(nome, padrao):
    return type(padrao)(sys.argv[sys.argv.index(nome) + 1]) if nome in sys.argv else padrao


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
    avaliar = (pos >= mt.MIN_JOGOS_AVALIAR) & (temporada >= PRIMEIRA_AVALIADA)

    def times_da(s):
        idx = por_temp[s]
        return set(c[idx]) | set(f[idx])

    def novatos_de(s):
        """Times de s sem nenhum jogo nas 3 temporadas anteriores."""
        antes = set()
        for k in range(1, 4):
            if s - k in por_temp:
                antes |= times_da(s - k)
        return times_da(s) - antes

    novatos = {s: novatos_de(s) for s in range(PRIMEIRA_NOVATOS, temporada.max() + 1)}

    def desempenho_temporada(s, t):
        """Ataque e defesa (gols/jogo ÷ média da liga) de t na temporada s inteira."""
        idx = por_temp[s]
        ml = (x[idx].mean() + y[idx].mean()) / 2
        mc, mv = c[idx] == t, f[idx] == t
        n = mc.sum() + mv.sum()
        return (x[idx][mc].sum() + y[idx][mv].sum()) / n / ml, (y[idx][mc].sum() + x[idx][mv].sum()) / n / ml

    def prior_novatos(s):
        """Ataque e defesa de partida dos novatos de s: média da 1ª temporada de novatos anteriores (encolhida)."""
        obs = [desempenho_temporada(sp, t) for sp in range(PRIMEIRA_NOVATOS, s) for t in novatos[sp]]
        if not obs:
            return 1.0, 1.0, 0
        a, d = np.mean([o[0] for o in obs]), np.mean([o[1] for o in obs])
        w = len(obs) / (len(obs) + N0_PRIOR)
        return 1 + (a - 1) * w, 1 + (d - 1) * w, len(obs)

    def configurar(s, nome):
        """Vetores tau e prior de cada time para a temporada s e a variante `nome`."""
        spec = VARIANTES[nome]
        if spec is None:
            return 0.0, None, None
        tau_todos, tau_nov, usa_prior = spec
        tau = np.full(T, float(tau_todos))
        pa, pd_ = np.ones(T), np.ones(T)
        pa0, pd0, _ = prior_novatos(s)
        for t in novatos.get(s, set()):
            tau[t] = tau_nov
            if usa_prior:
                pa[t], pd_[t] = pa0, pd0
        return tau, pa, pd_

    notas = {nome: [] for nome in VARIANTES}
    linhas = []
    for s in range(PRIMEIRA_AVALIADA, temporada.max() + 1):
        cfg = {nome: configurar(s, nome) for nome in VARIANTES}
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
            for nome, (tau, pa, pd_) in cfg.items():
                a, dd, hc, hf = ajustar("razao", tau, c[ii], f[ii], x[ii], y[ii], ww, T, pa, pd_)
                notas[nome].append(notas0(a[c[te]] * dd[f[te]] * hc, a[f[te]] * dd[c[te]] * hf, x[te], y[te]))
            linhas.append(te)
        print(f"  temporada {s} ok  (novatos: {sorted(clubes[t] for t in novatos[s])})", flush=True)
    linhas = np.concatenate(linhas)
    res = {k: np.vstack(v) for k, v in notas.items()}
    grupos = temporada[linhas]
    N = len(linhas)
    base = res["base"]
    eh_novato = np.array([(c[i] in novatos.get(temporada[i], ())) or (f[i] in novatos.get(temporada[i], ())) for i in linhas])
    print(f"\navaliados: {N} jogos ({PRIMEIRA_AVALIADA}-2026); {eh_novato.sum()} envolvem um novato, {(~eh_novato).sum()} não. ρ = 0")
    print(f"base: log-placar {base[:, 0].mean():.4f} | log V/E/D {base[:, 1].mean():.4f} | RPS {base[:, 2].mean():.4f}")

    def linha(rotulo, r, ref, mask):
        n = mask.sum()
        txt = []
        for col in (0, 1, 2):
            dd = r[mask, col] - ref[mask, col]
            ep = mt.ep_agrupado(dd, grupos[mask])
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(n):.5f} [{ep:.5f}]")
        us = np.unique(grupos[mask])
        dd = r[mask, 0] - ref[mask, 0]
        dv = r[mask, 1] - ref[mask, 1]
        print(f"   {rotulo:<18}{txt[0]:>32}{txt[1]:>32}{txt[2]:>32}"
              f"{f'{sum(dd[grupos[mask] == s].mean() > 0 for s in us)}/{len(us)}':>8}"
              f"{f'{sum(dv[grupos[mask] == s].mean() > 0 for s in us)}/{len(us)}':>8}")

    cab = (f"   {'variante':<18}{'dif. log-placar':>32}{'dif. log V/E/D':>32}{'dif. RPS':>32}{'plac.':>8}{'VED':>8}")
    for titulo, mask in (("JOGOS QUE ENVOLVEM UM NOVATO", eh_novato), ("OS DEMAIS JOGOS", ~eh_novato), ("TODOS OS JOGOS", np.ones(N, bool))):
        print(f"\n{titulo} (n = {mask.sum()}): diferença vs. base (log: + = melhor; RPS: - = melhor)")
        print(cab)
        for nome in list(VARIANTES)[1:]:
            linha(nome, res[nome], base, mask)
    print(f"\nEFEITO ADICIONAL DO PRIOR DE NOVATOS E DO TAU MAIOR (vs. r10) nos jogos com novato (n = {eh_novato.sum()})")
    print(cab)
    for nome in list(VARIANTES)[2:]:
        linha(nome, res[nome], res["r10"], eh_novato)

    # --------------------------- 2026 ---------------------------
    sel26 = temporada >= 2023
    w26 = 0.5 ** (2026 - temporada[sel26])
    ii26 = np.where(sel26)[0]
    pa0, pd0, nobs = prior_novatos(2026)
    print(f"\nNOVATOS EM 2026: {sorted(clubes[t] for t in novatos[2026])}")
    print(f"prior dos novatos (1ª temporada de {nobs} novatos de 2015-2025, encolhido): ataque {pa0:.3f}, defesa {pd0:.3f}")
    forcas = {}
    for nome in VARIANTES:
        tau, pa, pd_ = configurar(2026, nome)
        forcas[nome] = ajustar("razao", tau, c[ii26], f[ii26], x[ii26], y[ii26], w26, T, pa, pd_)
    times = sorted(set(df.loc[df["temporada"] == 2026, "mandante"]) | set(df.loc[df["temporada"] == 2026, "visitante"]))
    print(f"\nFORÇAS EM 2026 (ataque / defesa) dos novatos e de alguns times")
    mostrar = sorted(clubes[t] for t in novatos[2026]) + [t for t in FOCO if t not in [clubes[u] for u in novatos[2026]]]
    print(f"   {'time':<16}" + "".join(f"{nome:>18}" for nome in VARIANTES))
    for t in mostrar:
        i = indice[t]
        print(f"   {t + (' *' if t in FOCO else ''):<16}" + "".join(f"{forcas[nome][0][i]:>9.3f}/{forcas[nome][1][i]:<8.3f}" for nome in VARIANTES))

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
    nomes = list(VARIANTES)
    z4, tit = {}, {}
    for nome in nomes:
        a, dd, hc, hf = forcas[nome]
        P = ce.tabela(a[ch] * dd[cv] * hc, a[cv] * dd[ch] * hf, 0.0, 1.0).reshape(J, -1)
        cont, _ = ce.simular_2026(P, rc, rf, base_tab, T20, n_sim)
        z4[nome] = cont[:, T20 - 4:].sum(axis=1) / n_sim
        tit[nome] = cont[:, 0] / n_sim
    print(f"   {'time':<16}" + "".join(f"{nome:>16}" for nome in nomes) + f"{'r10_nov20_prior-base':>22}")
    for i in np.argsort(-z4["base"]):
        if max(z4[n_][i] for n_ in nomes) < 0.0005:
            continue
        print(f"   {times[i] + (' *' if times[i] in FOCO else ''):<16}" + "".join(f"{z4[n_][i] * 100:>16.1f}" for n_ in nomes)
              + f"{(z4['r10_nov20_prior'][i] - z4['base'][i]) * 100:>+22.1f}")
    print("   Título: " + " | ".join(f"{times[i]} " + "/".join(f"{tit[n_][i] * 100:.1f}" for n_ in nomes) for i in np.argsort(-tit["base"])[:2]))
    print("   Maior mudança absoluta no Z4 vs. base: " + " | ".join(
        f"{n_} {np.abs(z4[n_] - z4['base']).max() * 100:.1f} pp" for n_ in nomes[1:]))


if __name__ == "__main__":
    main()
