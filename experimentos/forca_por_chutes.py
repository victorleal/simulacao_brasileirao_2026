"""
Força dos times estimada com chutes (uma aproximação do xG) em vez de só gols.

Gols são raros e ruidosos: 34 jogos dão ±15% de erro só por sorte no ataque de cada time. Chutes (em especial no alvo)
acontecem muitas vezes mais e dizem o quanto o time criou, então estimam o ataque e a defesa com menos ruído.

DADOS: dados/escalacoes_espn.csv (coletar_escalacoes_espn.py) traz, por jogador e por jogo, chutes e chutes no alvo; somados por
time dão os chutes do jogo (2022-2026). Antes de 2022 não há chutes: esses jogos continuam entrando só com gols.

"XG DE CHUTES" (feito só com jogos anteriores a cada data, sem olhar o futuro):
    gols de um time no jogo ~ b1 x (chutes no alvo) + b2 x (chutes fora do alvo)       (regressão sem intercepto, mandantes e
    visitantes juntos), e o resultado é reescalado para a média de gols de mandante e de visitante.

MEDIDA USADA PARA ATAQUE E DEFESA em cada jogo: (1 - w) x gols + w x xG-de-chutes (com w = 0 é o modelo atual).
O resto é igual ao modelo atual: 10 jogos fictícios, 3 temporadas anteriores com peso 0,5^k, rho = 0.

VARIANTES: w = 0,25 / 0,5 / 0,75 / 1,0.

Avaliação: jogos a partir do 100º de cada temporada, 2023-2026, walk-forward; diferença pareada vs. base (modelo atual) em
log-placar, log V/E/D e RPS ± erro padrão por jogo [agrupado por temporada]; só o fim de campeonato (jogo 300+); e o Z4 de 2026
(1.000.000 simulações, mesmos sorteios).

Como rodar:
    python experimentos/forca_por_chutes.py
    python experimentos/forca_por_chutes.py --simulacoes 200000
"""

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import moral_do_time as mt             # noqa: E402
import complemento_espn                # noqa: E402
import calibracao_empate as ce         # noqa: E402
from ajuste_encolhido import ajustar, notas0   # noqa: E402

ARQ = RAIZ / "dados" / "escalacoes_espn.csv"
TAU = 10
PESOS_XG = [0.25, 0.5, 0.75, 1.0]
MIN_TREINO = 200
FOCO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]


def argumento(nome, padrao):
    return type(padrao)(sys.argv[sys.argv.index(nome) + 1]) if nome in sys.argv else padrao


def carregar_df():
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
    return df


def chutes_por_jogo(df):
    """Arrays (chutes, no alvo) do mandante e do visitante alinhados às linhas de df (NaN se o jogo não tem)."""
    e = pd.read_csv(ARQ, dtype={"evento": str})
    e["temporada"] = pd.to_datetime(e["data"].str.replace("Z", "", regex=False)).dt.year
    por = e.groupby(["evento", "lado"])[["chutes", "chutes_no_alvo"]].sum().unstack("lado")
    info = e.groupby("evento")[["temporada", "mandante", "visitante"]].first()
    mapa = {}
    for ev, r in info.iterrows():
        try:
            mapa[(int(r["temporada"]), r["mandante"], r["visitante"])] = (
                por.loc[ev, ("chutes", "home")], por.loc[ev, ("chutes_no_alvo", "home")],
                por.loc[ev, ("chutes", "away")], por.loc[ev, ("chutes_no_alvo", "away")])
        except KeyError:
            pass
    n = len(df)
    out = np.full((n, 4), np.nan)
    for i, k in enumerate(zip(df["temporada"], df["mandante"], df["visitante"])):
        v = mapa.get(k)
        if v is not None and (v[0] + v[2]) > 0:          # jogos sem nenhum chute registrado = dado ausente
            out[i] = v
    return out


def xg_de_chutes(treino, sh, x, y):
    """Coeficientes (b1, b2) e escalas casa/fora estimados com as linhas `treino`; devolve função (idx) -> (xg_casa, xg_fora)."""
    shh, soth, sha, sota = sh[treino, 0], sh[treino, 1], sh[treino, 2], sh[treino, 3]
    A = np.vstack([np.column_stack([soth, shh - soth]), np.column_stack([sota, sha - sota])])
    b = np.concatenate([x[treino], y[treino]])
    (b1, b2), *_ = np.linalg.lstsq(A, b, rcond=None)
    if b2 < 0:                                   # chute fora do alvo não pode "tirar" gol: refaz só com os chutes no alvo
        b1, b2 = np.linalg.lstsq(A[:, :1], b, rcond=None)[0][0], 0.0
    esc_c = x[treino].mean() / (b1 * soth + b2 * (shh - soth)).mean()
    esc_f = y[treino].mean() / (b1 * sota + b2 * (sha - sota)).mean()

    def f(idx):
        return (esc_c * (b1 * sh[idx, 1] + b2 * (sh[idx, 0] - sh[idx, 1])),
                esc_f * (b1 * sh[idx, 3] + b2 * (sh[idx, 2] - sh[idx, 3])))
    return f, (b1, b2, esc_c, esc_f)


def main():
    n_sim = argumento("--simulacoes", 1_000_000)
    df = carregar_df()
    sh = chutes_por_jogo(df)
    tem_ch = np.isfinite(sh).all(axis=1)
    n = len(df)
    print(f"{n} jogos no banco; {int(tem_ch.sum())} com chutes (2022-2026). Cobertura por temporada: " + ", ".join(
        f"{s}: {int(tem_ch[(df['temporada'] == s).to_numpy()].sum())}/{int((df['temporada'] == s).sum())}" for s in range(2022, 2027)))
    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    T = len(clubes)
    indice = {t: i for i, t in enumerate(clubes)}
    c = df["mandante"].map(indice).to_numpy()
    f = df["visitante"].map(indice).to_numpy()
    x, y = df["gols_mandante"].to_numpy().astype(float), df["gols_visitante"].to_numpy().astype(float)
    temporada, data = df["temporada"].to_numpy(), df["data"].to_numpy()
    por_temp = {s: np.where(temporada == s)[0] for s in np.unique(temporada)}
    pos = np.zeros(n, dtype=int)
    for s, idx in por_temp.items():
        for d in np.unique(data[idx]):
            pos[idx[data[idx] == d]] = (data[idx] < d).sum()
    avaliar = (pos >= mt.MIN_JOGOS_AVALIAR) & (temporada >= 2023)

    # diagnóstico: quanto os chutes explicam dos gols
    idx_t = np.where(tem_ch)[0]
    fn, (b1, b2, ec, ef) = xg_de_chutes(idx_t, sh, x, y)
    xc, xf = fn(idx_t)
    print(f"gols por chute no alvo = {b1:.3f}, por chute fora do alvo = {b2:.3f}; escalas casa/fora {ec:.3f}/{ef:.3f}")
    print(f"correlação gols x xG-de-chutes (jogo a jogo, todos os jogos): {np.corrcoef(np.concatenate([x[idx_t], y[idx_t]]), np.concatenate([xc, xf]))[0, 1]:.3f}")
    # reprodutibilidade por time-temporada: gols e xG da 1ª metade prevêem os da 2ª?
    r_gol, r_xg, r_mix = [], [], []
    for s in range(2022, 2026):
        i_s = por_temp[s][tem_ch[por_temp[s]]]
        meio = len(i_s) // 2
        a_, b_ = i_s[:meio], i_s[meio:]
        xa, xb = fn(a_), fn(b_)
        for t in range(T):
            def media(idxs, mx, my):
                m1, m2 = c[idxs] == t, f[idxs] == t
                if m1.sum() + m2.sum() == 0:
                    return np.nan
                return (mx[m1].sum() + my[m2].sum()) / (m1.sum() + m2.sum())
            g1 = media(a_, x[a_], y[a_]); g2 = media(b_, x[b_], y[b_])
            x1 = media(a_, xa[0], xa[1]); x2 = media(b_, xb[0], xb[1])
            if all(np.isfinite([g1, g2, x1, x2])):
                r_gol.append((g1, g2)); r_xg.append((x1, g2)); r_mix.append((0.5 * g1 + 0.5 * x1, g2))
    corr = lambda v: np.corrcoef(*np.array(v).T)[0, 1]
    print(f"correlação da 1ª metade da temporada com os GOLS da 2ª metade (ataque, por time-temporada, 2022-2025, n={len(r_gol)}): "
          f"gols {corr(r_gol):.3f} | xG de chutes {corr(r_xg):.3f} | 50% + 50% {corr(r_mix):.3f}")

    variantes = [("base", 0.0)] + [(f"xg_{int(w * 100)}", w) for w in PESOS_XG]
    notas = {nome: [] for nome, _ in variantes}
    linhas = []
    for s in range(2023, temporada.max() + 1):
        idx_s = np.where((temporada == s) & avaliar)[0]
        for d in np.unique(data[idx_s]):
            te = idx_s[data[idx_s] == d]
            treino = np.where(tem_ch & (data < d))[0]
            atual = por_temp[s][data[por_temp[s]] < d]
            idx, pesos = [atual], [np.ones(len(atual))]
            for k in range(1, mt.K_TEMPORADAS + 1):
                if s - k in por_temp:
                    idx.append(por_temp[s - k])
                    pesos.append(np.full(len(por_temp[s - k]), mt.PESO ** k))
            ii, ww = np.concatenate(idx), np.concatenate(pesos)
            fn, _ = xg_de_chutes(treino, sh, x, y)
            usa = tem_ch[ii]
            xgc, xgf = x[ii].copy(), y[ii].copy()
            xc_, xf_ = fn(ii[usa])
            xgc[usa], xgf[usa] = xc_, xf_
            for nome, w in variantes:
                xm, ym = (1 - w) * x[ii] + w * xgc, (1 - w) * y[ii] + w * xgf
                a, dd, hc, hf = ajustar("razao", TAU, c[ii], f[ii], xm, ym, ww, T)
                notas[nome].append(notas0(a[c[te]] * dd[f[te]] * hc, a[f[te]] * dd[c[te]] * hf, x[te].astype(int), y[te].astype(int)))
            linhas.append(te)
    linhas = np.concatenate(linhas)
    res = {k: np.vstack(v) for k, v in notas.items()}
    grupos, posj = temporada[linhas], pos[linhas]
    N = len(linhas)
    base = res["base"]
    print(f"\navaliados: {N} jogos (2023-2026, a partir do 100º jogo); rho = 0; encolhimento de {TAU} jogos")
    print(f"base: log-placar {base[:, 0].mean():.4f} | log V/E/D {base[:, 1].mean():.4f} | RPS {base[:, 2].mean():.4f}")

    def linha(rotulo, r, mask):
        k_ = mask.sum()
        txt = []
        for col in (0, 1, 2):
            dd = r[mask, col] - base[mask, col]
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(k_):.5f} [{mt.ep_agrupado(dd, grupos[mask]):.5f}]")
        us = np.unique(grupos[mask])
        dp, dv = r[mask, 0] - base[mask, 0], r[mask, 1] - base[mask, 1]
        print(f"   {rotulo:<8}{txt[0]:>32}{txt[1]:>32}{txt[2]:>32}"
              f"{f'{sum(dp[grupos[mask] == s].mean() > 0 for s in us)}/{len(us)}':>8}"
              f"{f'{sum(dv[grupos[mask] == s].mean() > 0 for s in us)}/{len(us)}':>8}")

    cab = f"   {'variante':<8}{'dif. log-placar':>32}{'dif. log V/E/D':>32}{'dif. RPS':>32}{'plac.':>8}{'VED':>8}"
    for titulo, mask in (("TODOS OS JOGOS", np.ones(N, bool)), ("SÓ O FIM DE CAMPEONATO (jogo 300+)", posj >= 300)):
        print(f"\n{titulo} (n = {mask.sum()}): diferença vs. base (log: + = melhor; RPS: - = melhor)")
        print(cab)
        for nome, _ in variantes[1:]:
            linha(nome, res[nome], mask)
    print("\n   Por temporada, dif. log-placar (x1000) vs. base:")
    print("   " + f"{'temp.':<7}{'jogos':>6}" + "".join(f"{nome:>9}" for nome, _ in variantes[1:]))
    for s in np.unique(grupos):
        mk = grupos == s
        print("   " + f"{s:<7}{mk.sum():>6}" + "".join(f"{(res[nome][mk, 0] - base[mk, 0]).mean() * 1000:>+9.2f}" for nome, _ in variantes[1:]))

    # --------------------------- Z4 de 2026 ---------------------------
    sel26 = temporada >= 2023
    ii26 = np.where(sel26)[0]
    w26 = 0.5 ** (2026 - temporada[sel26])
    fn, _ = xg_de_chutes(np.where(tem_ch)[0], sh, x, y)
    usa = tem_ch[ii26]
    xgc, xgf = x[ii26].copy(), y[ii26].copy()
    xc_, xf_ = fn(ii26[usa])
    xgc[usa], xgf[usa] = xc_, xf_
    forc = {}
    for nome, w in variantes:
        forc[nome] = ajustar("razao", TAU, c[ii26], f[ii26], (1 - w) * x[ii26] + w * xgc, (1 - w) * y[ii26] + w * xgf, w26, T)
    times = sorted(set(df.loc[df["temporada"] == 2026, "mandante"]) | set(df.loc[df["temporada"] == 2026, "visitante"]))
    print("\nFORÇAS EM 2026 (ataque / defesa)")
    print(f"   {'time':<16}" + "".join(f"{nome:>16}" for nome, _ in variantes))
    for t in FOCO + ["Remo", "Flamengo RJ", "Palmeiras"]:
        i = indice[t]
        print(f"   {t:<16}" + "".join(f"{forc[nome][0][i]:>8.3f}/{forc[nome][1][i]:<7.3f}" for nome, _ in variantes))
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
    for nome, _ in variantes:
        a, dd, hc, hf = forc[nome]
        P = ce.tabela(a[ch] * dd[cv] * hc, a[cv] * dd[ch] * hf, 0.0, 1.0).reshape(J, -1)
        cont, _ = ce.simular_2026(P, rc, rf, base_tab, T20, n_sim)
        z4.append(cont[:, T20 - 4:].sum(axis=1) / n_sim)
        tit.append(cont[:, 0] / n_sim)
    print(f"   {'time':<16}" + "".join(f"{nome:>10}" for nome, _ in variantes))
    for i in np.argsort(-z4[0]):
        if max(zz[i] for zz in z4) < 0.0005:
            continue
        print(f"   {times[i] + (' *' if times[i] in FOCO else ''):<16}" + "".join(f"{zz[i] * 100:>10.1f}" for zz in z4))
    print("   Título: " + " | ".join(f"{times[i]} " + "/".join(f"{e[i] * 100:.1f}" for e in tit) for i in np.argsort(-tit[0])[:2]))
    print("   Maior mudança absoluta no Z4 vs. base: " + " | ".join(
        f"{variantes[k][0]} {np.abs(z4[k] - z4[0]).max() * 100:.1f} pp" for k in range(1, len(variantes))))


if __name__ == "__main__":
    main()
