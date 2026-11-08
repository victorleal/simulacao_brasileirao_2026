"""
Teste: mando de campo próprio de cada time (encolhido em direção à média da liga).

Hoje o modelo usa o mesmo mando para todos (média de gols de mandante e de visitante da liga). Aqui cada
time ganha fatores próprios, medidos nos jogos passados e encolhidos para 1 (= igual à liga):

    fator = (gols observados + K) / (gols esperados pela base + K)

  - gols observados / esperados: soma ponderada (peso 1 na temporada atual, 0,5^k nas anteriores) dos
    jogos do time naquele papel; "esperados" = o que a base (forças do atalho, mando global) previa.
  - K = quanto de "gols esperados" fictícios puxam o fator para 1. K pequeno = confia no time; K muito
    grande = todos iguais (o modelo atual).

Variantes:
  casa        4 fatores só do mandante: gols que o time faz em casa e gols que sofre em casa
              lambda' = lambda * f_pro_casa[mandante]      mu' = mu * f_contra_casa[mandante]
  casa+fora   além disso, os fatores do visitante fora de casa
              lambda' = lambda * f_pro_casa[mandante] * f_contra_fora[visitante]
              mu'     = mu     * f_pro_fora[visitante] * f_contra_casa[mandante]

BASE: igual ao modelo final (atalho, 3 temporadas anteriores com peso 0,5^k, rho = 0), walk-forward:
cada data é prevista só com jogos anteriores. Avaliação a partir do 100º jogo de cada temporada,
2013-2026. Métricas: log-placar, log V/E/D, RPS; diferença pareada vs. base ± erro padrão (por jogo e
agrupado por temporada). Também: K escolhido só com temporadas anteriores (sem trapacear).

Parte final: Z4 de 2026 com a base e com as melhores variantes (1.000.000 simulações, mesmos sorteios).

Como rodar:
    python experimentos/mando_por_time.py                      # 1.000.000 simulações
    python experimentos/mando_por_time.py --simulacoes 200000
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

KS = [10, 25, 50, 100, 200, 500]       # em "gols esperados" fictícios
FOCO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]
PRIMEIRA_SELECAO = 2016                # K escolhido só com temporadas anteriores, a partir daqui


def argumento(nome, padrao):
    return type(padrao)(sys.argv[sys.argv.index(nome) + 1]) if nome in sys.argv else padrao


def fatores(c, f, x, y, ii, ww, at, de, mc, mf, T):
    """Observado e esperado (pela base) de cada time em cada papel, com os jogos ii e pesos ww."""
    lam_ii = at[c[ii]] * de[f[ii]] * mc
    mu_ii = at[f[ii]] * de[c[ii]] * mf
    b = lambda idx, v: np.bincount(idx, ww * v, T)
    return {
        "pro_casa": (b(c[ii], x[ii]), b(c[ii], lam_ii)),
        "con_casa": (b(c[ii], y[ii]), b(c[ii], mu_ii)),
        "pro_fora": (b(f[ii], y[ii]), b(f[ii], mu_ii)),
        "con_fora": (b(f[ii], x[ii]), b(f[ii], lam_ii)),
    }


def fator(par, K):
    obs, esp = par
    return (obs + K) / (esp + K)


def lambdas_variante(var, K, fat, lam, mu, ch, cv):
    """lambda e mu ajustados; ch = índices dos mandantes, cv = dos visitantes."""
    l2 = lam * fator(fat["pro_casa"], K)[ch]
    m2 = mu * fator(fat["con_casa"], K)[ch]
    if var == "casa+fora":
        l2 = l2 * fator(fat["con_fora"], K)[cv]
        m2 = m2 * fator(fat["pro_fora"], K)[cv]
    return l2, m2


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

    lam0, mu0, pos = mt.passo1_base(df, T, c, f, x, y)
    avaliar = (pos >= mt.MIN_JOGOS_AVALIAR) & (temporada >= mt.PRIMEIRA_AVALIADA)
    por_temp = {s: np.where(temporada == s)[0] for s in np.unique(temporada)}

    chaves = ["base"] + [(v, K) for v in ("casa", "casa+fora") for K in KS]
    notas = {k: [] for k in chaves}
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
            at, de, mc, mf = mt.forcas(T, c[ii], f[ii], x[ii], y[ii], ww, 0.0)
            lam = at[c[te]] * de[f[te]] * mc
            mu = at[f[te]] * de[c[te]] * mf
            fat = fatores(c, f, x, y, ii, ww, at, de, mc, mf, T)
            notas["base"].append(notas0(lam, mu, x[te], y[te]))
            for v in ("casa", "casa+fora"):
                for K in KS:
                    l2, m2 = lambdas_variante(v, K, fat, lam, mu, c[te], f[te])
                    notas[(v, K)].append(notas0(l2, m2, x[te], y[te]))
            linhas.append(te)
    linhas = np.concatenate(linhas)
    res = {k: np.vstack(v) for k, v in notas.items()}
    grupos = temporada[linhas]
    N = len(linhas)
    temps = np.unique(grupos)
    base = res["base"]
    print(f"{len(df)} jogos (2012-2026); avaliados: {N} (a partir do 100º jogo, 2013-2026); rho = 0")
    print(f"base: log-placar {base[:, 0].mean():.4f} | log-resultado {base[:, 1].mean():.4f} | RPS {base[:, 2].mean():.4f}")

    def linha(nome, r, mask=None):
        mk = np.ones(N, bool) if mask is None else mask
        n = mk.sum()
        txt = []
        for col in (0, 1, 2):
            dd = (r[mk, col] - base[mk, col])
            ep = mt.ep_agrupado(dd, grupos[mk]) if len(np.unique(grupos[mk])) > 2 else float("nan")
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(n):.5f} [{ep:.5f}]")
        dd = r[mk, 0] - base[mk, 0]
        mel = sum(dd[grupos[mk] == s].mean() > 0 for s in np.unique(grupos[mk]))
        print(f"   {nome:<18}{txt[0]:>32}{txt[1]:>32}{txt[2]:>32}{f'{mel} de {len(np.unique(grupos[mk]))}':>12}")

    print("\n1. BACKTEST: diferença vs. base (log: + = melhor; RPS: - = melhor); ± EP por jogo [EP por temporada]")
    print(f"   {'variante':<18}{'dif. log-placar':>32}{'dif. log-resultado':>32}{'dif. RPS':>32}{'temp. melhores':>12}")
    for v in ("casa", "casa+fora"):
        for K in KS:
            linha(f"{v} K={K}", res[(v, K)])

    # K escolhido só com temporadas anteriores: para cada temporada >= PRIMEIRA_SELECAO, o K de maior
    # log-placar acumulado nas temporadas avaliadas ANTES dela
    print(f"\n2. K ESCOLHIDO SÓ COM TEMPORADAS ANTERIORES (a partir de {PRIMEIRA_SELECAO}; K = 'infinito' = base)")
    escolhido = {}
    for v in ("casa", "casa+fora"):
        sel_res = np.zeros_like(base)
        usados = np.zeros(N, bool)
        ks_usados = {}
        for s in temps:
            if s < PRIMEIRA_SELECAO:
                continue
            ant = grupos < s
            melhor, melhor_val = None, base[ant, 0].mean()
            for K in KS:
                val = res[(v, K)][ant, 0].mean()
                if val > melhor_val:
                    melhor, melhor_val = K, val
            mk = grupos == s
            sel_res[mk] = base[mk] if melhor is None else res[(v, melhor)][mk]
            usados |= mk
            ks_usados[s] = melhor
        escolhido[v] = ks_usados
        print(f"   {v}: K escolhido por temporada: " + ", ".join(f"{s}:{ks_usados[s] or 'inf'}" for s in ks_usados))
        linha(f"{v} (K auto)", sel_res, usados)

    # tamanho dos fatores com todos os jogos (para o leitor ter ideia do efeito)
    sel26 = temporada >= 2023
    w26 = 0.5 ** (2026 - temporada[sel26])
    at, de, mc, mf = mt.forcas(T, c[sel26], f[sel26], x[sel26], y[sel26], w26, 0.0)
    fat26 = fatores(c, f, x, y, np.where(sel26)[0], w26, at, de, mc, mf, T)
    times = sorted(set(df.loc[df["temporada"] == 2026, "mandante"]) | set(df.loc[df["temporada"] == 2026, "visitante"]))
    print("\n3. FATORES DE MANDO DE CADA TIME HOJE (K = 50; 1,00 = igual à liga)")
    print(f"   {'time':<16}{'gols em casa':>13}{'gols sofr. casa':>16}{'gols fora':>11}{'gols sofr. fora':>17}")
    for t in times:
        i = indice[t]
        print(f"   {t + (' *' if t in FOCO else ''):<16}" + "".join(
            f"{fator(fat26[k], 50)[i]:>{w}.2f}" for k, w in (("pro_casa", 13), ("con_casa", 16),
                                                              ("pro_fora", 11), ("con_fora", 17))))
    allf = np.array([[fator(fat26[k], 50)[indice[t]] for k in fat26] for t in times])
    print(f"   desvio padrão entre times (K = 50): {allf.std(axis=0).round(3).tolist()}  (casa, sofr. casa, fora, sofr. fora)")

    # --------------------------- Z4 de 2026 ---------------------------
    # K para a simulação: o de melhor log-placar médio em toda a amostra (só para mostrar o efeito)
    melhores = {}
    for v in ("casa", "casa+fora"):
        melhores[v] = max(KS, key=lambda K: res[(v, K)][:, 0].mean())
    print(f"\n4. Z4 DE 2026: {n_sim:,} simulações por variante (mesmos sorteios). K com melhor log-placar: "
          f"casa = {melhores['casa']}, casa+fora = {melhores['casa+fora']}".replace(",", "."))
    jogados = set(zip(df.loc[df["temporada"] == 2026, "mandante"], df.loc[df["temporada"] == 2026, "visitante"]))
    T20 = len(times)
    idx20 = {t: i for i, t in enumerate(times)}
    restantes = [(a, b) for a, b in itertools.permutations(times, 2) if (a, b) not in jogados]
    J = len(restantes)
    rc = np.array([idx20[a] for a, _ in restantes])
    rf = np.array([idx20[b] for _, b in restantes])
    ch = np.array([indice[a] for a, _ in restantes])
    cv = np.array([indice[b] for _, b in restantes])
    lam_r = at[ch] * de[cv] * mc
    mu_r = at[cv] * de[ch] * mf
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

    variantes = [("base", None, None)] + [(f"{v} K={melhores[v]}", v, melhores[v]) for v in ("casa", "casa+fora")]
    z4, emp = [], []
    for nome, v, K in variantes:
        l2, m2 = (lam_r, mu_r) if v is None else lambdas_variante(v, K, fat26, lam_r, mu_r, ch, cv)
        P = ce.tabela(l2, m2, 0.0, 1.0).reshape(J, -1)
        cont, _ = ce.simular_2026(P, rc, rf, base_tab, T20, n_sim)
        z4.append(cont[:, T20 - 4:].sum(axis=1) / n_sim)
        emp.append(cont[:, 0] / n_sim)
    print(f"   {'time':<16}" + "".join(f"{nome:>16}" for nome, _, _ in variantes) + f"{'dif. 2º-base':>14}{'dif. 3º-base':>14}")
    for i in np.argsort(-z4[0]):
        if max(zz[i] for zz in z4) < 0.0005:
            continue
        print(f"   {times[i] + (' *' if times[i] in FOCO else ''):<16}" + "".join(f"{zz[i] * 100:>16.1f}" for zz in z4)
              + f"{(z4[1][i] - z4[0][i]) * 100:>+14.1f}{(z4[2][i] - z4[0][i]) * 100:>+14.1f}")
    print("   Título: " + " | ".join(f"{times[i]} " + "/".join(f"{e[i] * 100:.1f}" for e in emp)
                                    for i in np.argsort(-emp[0])[:2]))
    print(f"   Maior mudança absoluta no Z4: " + " | ".join(
        f"{variantes[k][0]} {np.abs(z4[k] - z4[0]).max() * 100:.1f} pp" for k in (1, 2)))


if __name__ == "__main__":
    main()
