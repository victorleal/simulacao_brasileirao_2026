"""
Página de verificação do modelo: graficos/verificacao.html

  1. Cabeçalho: quais temporadas entram na previsão de 2026 (e com que peso) e os 10 placares mais frequentes
     de cada temporada passada, ao lado do que o modelo esperava para esses mesmos placares.
  2. Temporada 2026: placares mais frequentes até agora + quanto o modelo acertou (placar e V/E/D).
  3. Seletor de time: cada jogo de 2026 com o placar real e o placar mais provável que o modelo apontou. Os
     jogos já disputados são previstos "às cegas": só com os jogos anteriores àquela data (e as 3 temporadas
     passadas), sem enxergar o próprio resultado. Nos jogos que faltam o placar oficial fica em branco e o
     placar mostrado é o do modelo atual.
  4. Como o modelo transforma gols esperados em placar, V/E/D e classificação final (Poisson, com números reais:
     Grêmio x Mirassol, uma simulação completa de exemplo e as probabilidades de posição de 1 milhão de simulações).

Pré-requisito: python simulacao_final.py (grava dados/forcas_times.csv, parametros_modelo.csv,
distribuicao_posicoes.csv e metadados_modelo_principal.json).

Como rodar:
    python grafico_verificacao.py
"""

import csv
import datetime as dt
import html
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PASTA = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA / "experimentos"))

import ajuste_mle_backtest as m        # noqa: E402
import moral_do_time as mt             # noqa: E402
import complemento_espn                # noqa: E402
from ajuste_encolhido import ajustar                                   # noqa: E402
from grafico_rodadas import atribuir_rodadas, carregar_agenda, nome   # noqa: E402

SAIDA = PASTA / "graficos" / "verificacao.html"
TEMPORADA = 2026
ANTERIORES = [2023, 2024, 2025]
PESO = 0.5
TOP = 10
MAX = m.MAX_GOLS
EXEMPLO = ("Gremio", "Mirassol")
SEMENTE_EXEMPLO = 7
JOGOS_FICTICIOS = 10    # encolhimento do modelo atual (simulacao_final.py)
SEMENTE_SIM = 2026     # sorteios dos placares dos jogos já disputados (previsão feita antes de cada jogo)


def pct(v, casas=1):
    return f"{v * 100:.{casas}f}".replace(".", ",") + "%"


def num(v, casas=3):
    return f"{v:.{casas}f}".replace(".", ",")


def milhar(n):
    return f"{n:,}".replace(",", ".")


# ----------------------------------------------------------------------
# DADOS
# ----------------------------------------------------------------------
def carregar_jogos():
    df = mt.carregar()
    t26 = df[df["temporada"] == TEMPORADA]
    extra = complemento_espn.jogos_faltantes(set(zip(t26["mandante"], t26["visitante"])))
    if extra:
        df = pd.concat([df, pd.DataFrame({
            "temporada": TEMPORADA, "data": [pd.Timestamp(f"{j['data']:%Y-%m-%d}") for j in extra],
            "mandante": [j["mandante"] for j in extra], "visitante": [j["visitante"] for j in extra],
            "gols_mandante": [j["gols_mandante"] for j in extra],
            "gols_visitante": [j["gols_visitante"] for j in extra],
            "oddH": np.nan, "oddD": np.nan, "oddA": np.nan})], ignore_index=True)
        df = df.sort_values(["temporada", "data"], kind="stable").reset_index(drop=True)
    return df, extra


def previsoes_as_cegas(df):
    """
    lambda e mu de cada jogo de 2023 a 2026, previstos só com jogos de datas anteriores (as 3 temporadas anteriores
    com peso 0,5^k + os jogos da temporada até o dia anterior), com o mesmo encolhimento do modelo atual.
    """
    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    indice = {t: i for i, t in enumerate(clubes)}
    T = len(clubes)
    c = df["mandante"].map(indice).to_numpy()
    f = df["visitante"].map(indice).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    temporada, data = df["temporada"].to_numpy(), df["data"].to_numpy()
    por_temp = {s: np.where(temporada == s)[0] for s in np.unique(temporada)}
    lam, mu = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for s in ANTERIORES + [TEMPORADA]:
        for d in np.unique(data[por_temp[s]]):
            te = por_temp[s][data[por_temp[s]] == d]
            idx, pesos = [por_temp[s][data[por_temp[s]] < d]], [np.ones((data[por_temp[s]] < d).sum())]
            for k in range(1, 4):
                if s - k in por_temp:
                    idx.append(por_temp[s - k])
                    pesos.append(np.full(len(por_temp[s - k]), PESO ** k))
            ii, ww = np.concatenate(idx), np.concatenate(pesos)
            a, dd, hc, hf = ajustar("razao", JOGOS_FICTICIOS, c[ii], f[ii], x[ii], y[ii], ww, T)
            lam[te] = a[c[te]] * dd[f[te]] * hc
            mu[te] = a[f[te]] * dd[c[te]] * hf
    return lam, mu


def resumo_placares(P, x, y, n_top=TOP):
    """Placares mais frequentes (real) e a frequência esperada pelo modelo para os mesmos placares."""
    n = len(x)
    cont = Counter(zip(x.tolist(), y.tolist()))
    linhas = []
    for (gx, gy), k in cont.most_common(n_top):
        esp = float(P[:, min(gx, MAX), min(gy, MAX)].mean())
        linhas.append({"x": gx, "y": gy, "n": k, "obs": k / n, "esp": esp})
    return linhas


def estatistica_temporada(df, idx, P):
    x, y = df["gols_mandante"].to_numpy()[idx], df["gols_visitante"].to_numpy()[idx]
    return {
        "jogos": int(len(idx)),
        "gols_casa": float(x.mean()), "gols_fora": float(y.mean()),
        "vit_casa": float((x > y).mean()), "empates": float((x == y).mean()), "vit_fora": float((x < y).mean()),
        "esp_vit_casa": float(np.tril(P, -1).sum(axis=(1, 2)).mean()),
        "esp_empates": float(np.trace(P, axis1=1, axis2=2).mean()),
        "top": resumo_placares(P, x, y),
    }


def resumo_sim(cont, n):
    """
    Placar mais frequente (x, y, fração das simulações) e fração de vitória do mandante / empate / vitória do
    visitante, a partir da contagem de cada placar nas n simulações (vetor de (MAX+1)^2, linha = gols do mandante).
    """
    k = int(np.argmax(cont))
    gx, gy = divmod(k, MAX + 1)
    M = np.asarray(cont).reshape(MAX + 1, MAX + 1)
    v = float(np.tril(M, -1).sum()) / n
    e = float(np.trace(M)) / n
    return gx, gy, float(M[gx, gy]) / n, v, e, 1 - v - e


def contagens_do_csv(restantes, n_sim):
    """Contagem de cada placar nas simulações da rodada principal (dados/placares_simulados.csv), por jogo."""
    por_jogo = {j: np.zeros((MAX + 1) ** 2, dtype=np.int64) for j in restantes}
    with open(PASTA / "dados" / "placares_simulados.csv", encoding="utf-8") as f:
        for l in csv.DictReader(f):
            j = (l["mandante"], l["visitante"])
            if j in por_jogo:
                por_jogo[j][int(l["gols_mandante"]) * (MAX + 1) + int(l["gols_visitante"])] = int(l["contagem"])
    for j, v in por_jogo.items():
        if v.sum() != n_sim:
            raise SystemExit(f"placares_simulados.csv não bate com as {n_sim} simulações no jogo {j}: rode simulacao_final.py de novo.")
    return por_jogo


# ----------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------
def classe_placar(x, y):
    return "c-casa" if x > y else "c-empate" if x == y else "c-fora"


def lista_top(linhas, escala):
    itens = []
    for r in linhas:
        itens.append(
            f'<li title="{r["x"]} x {r["y"]}: saiu {r["n"]} vezes ({pct(r["obs"])}); o modelo esperava {pct(r["esp"])}">'
            f'<span class="placar">{r["x"]} x {r["y"]}</span>'
            f'<span class="trilho"><span class="barra {classe_placar(r["x"], r["y"])}" style="width:{r["obs"] / escala * 100:.1f}%"></span>'
            f'<span class="marca" style="left:{min(r["esp"] / escala, 1) * 100:.1f}%"></span></span>'
            f'<span class="pct">{pct(r["obs"])}<small>{pct(r["esp"])}</small></span></li>')
    return '<ul class="placares">' + "".join(itens) + "</ul>"


def tabela_html(cabecalho, linhas, classes=None):
    ths = "".join(f'<th class="{c}">{h}</th>' for h, c in zip(cabecalho, classes or [""] * len(cabecalho)))
    trs = ""
    for l in linhas:
        trs += "<tr>" + "".join(f'<td class="{c}">{v}</td>' for v, c in zip(l, classes or [""] * len(l))) + "</tr>"
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"


def pmf(lam, k):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def secao_poisson(forcas, par, sim_exemplo, times, base, restantes_rc, P_rest, n_sim, dist, df26):
    """Explicação com números reais: Grêmio x Mirassol, simulação de exemplo e distribuição de posições."""
    casa, fora = EXEMPLO
    mc, mf, rho = par
    ac, dc = forcas.loc[casa, "ataque"], forcas.loc[casa, "defesa"]
    af, dfo = forcas.loc[fora, "ataque"], forcas.loc[fora, "defesa"]
    lam = ac * dfo * mc
    mu = af * dc * mf
    N = 6
    pa = [pmf(lam, k) for k in range(N)]
    pb = [pmf(mu, k) for k in range(N)]
    P = m.tabela_placares(np.array([lam]), np.array([mu]), rho)[0]
    pv, pe, pd_ = float(np.tril(P, -1).sum()), float(np.trace(P)), float(np.triu(P, 1).sum())
    resto = 1 - float(P[:N, :N].sum())

    # 1. gols esperados
    passo1 = tabela_html(
        ["", "ataque", "defesa", "média de gols da liga (jogando em casa / fora)", "gols esperados"],
        [[f"<b>{nome(casa)}</b> (mandante)", num(ac), num(dc), f"{num(mc)} (em casa)",
          f"λ = {num(ac)} × {num(dfo)} (defesa do {nome(fora)}) × {num(mc)} = <b>{num(lam, 2)}</b>"],
         [f"<b>{nome(fora)}</b> (visitante)", num(af), num(dfo), f"{num(mf)} (fora)",
          f"μ = {num(af)} × {num(dc)} (defesa do {nome(casa)}) × {num(mf)} = <b>{num(mu, 2)}</b>"]],
        ["", "num", "num", "num", ""])

    # 2. Poisson: gols de cada time
    escala = max(max(pa), max(pb))

    def barras(ps, cls):
        return "".join(
            f'<li><span class="placar">{k} gol{"" if k == 1 else "s"}</span><span class="trilho">'
            f'<span class="barra {cls}" style="width:{p / escala * 100:.1f}%"></span></span><span class="pct">{pct(p)}</span></li>'
            for k, p in enumerate(ps))

    passo2 = (f'<div class="duas"><div><h4>{nome(casa)} (λ = {num(lam, 2)})</h4><ul class="placares">{barras(pa, "c-casa")}</ul></div>'
              f'<div><h4>{nome(fora)} (μ = {num(mu, 2)})</h4><ul class="placares">{barras(pb, "c-fora")}</ul></div></div>')

    # 3. matriz de placares
    cab = "".join(f"<th class='num'>{nome(fora)}<br>{k}</th>" for k in range(N))
    linhas_m = ""
    for i in range(N):
        cels = ""
        for j in range(N):
            cls = "cv" if i > j else "ce" if i == j else "cd"
            forte = " forte" if P[i, j] == P[:N, :N].max() else ""
            cels += f'<td class="num {cls}{forte}" title="{i} x {j}: {pct(P[i, j], 2)}">{pct(P[i, j])}</td>'
        linhas_m += f"<tr><th>{nome(casa)} {i}</th>{cels}</tr>"
    passo3 = (f'<div class="rolagem"><table class="matriz"><thead><tr><th></th>{cab}</tr></thead><tbody>{linhas_m}</tbody></table></div>'
              f'<p class="nota">Cada célula é a chance daquele placar: P(gols do {nome(casa)} = i) × P(gols do {nome(fora)} = j), '
              f'por exemplo 1 x 1 = {pct(pa[1])} × {pct(pb[1])} = {pct(pa[1] * pb[1], 2)} (a pequena diferença para a célula vem da '
              f'renormalização no corte de 10 gols). O quadro mostra de 0 a 5 gols; os placares com 6 ou mais gols de algum lado somam '
              f'{pct(resto)} e entram nas somas abaixo. Azul = vitória do mandante, cinza = empate, laranja = vitória do visitante.</p>')

    # 4. V/E/D
    diag = " + ".join(pct(P[k, k]) for k in range(4)) + " + …"
    passo4 = (f'<div class="vde-grande"><div class="resultado"><div class="c-casa" style="flex:{pv}"></div>'
              f'<div class="c-empate" style="flex:{pe}"></div><div class="c-fora" style="flex:{pd_}"></div></div>'
              f'<div class="vde"><span><i class="q c-casa"></i>vitória do {nome(casa)}: <b>{pct(pv)}</b></span>'
              f'<span><i class="q c-empate"></i>empate: <b>{pct(pe)}</b></span>'
              f'<span><i class="q c-fora"></i>vitória do {nome(fora)}: <b>{pct(pd_)}</b></span></div></div>'
              f'<ul class="lista">'
              f'<li><b>Vitória do mandante</b> = soma de todas as células em que os gols do {nome(casa)} superam os do {nome(fora)} '
              f'(1x0, 2x0, 2x1, 3x0, …) = {pct(pv)}.</li>'
              f'<li><b>Empate</b> = soma da diagonal = 0x0 + 1x1 + 2x2 + … = {diag} = {pct(pe)}.</li>'
              f'<li><b>Vitória do visitante</b> = o que sobra (0x1, 0x2, 1x2, …) = {pct(pd_)}.</li>'
              f'<li>Nas <b>{milhar(n_sim)} simulações</b> da rodada principal, esse jogo terminou em vitória do {nome(casa)} em {pct(sim_exemplo[0])}, '
              f'empate em {pct(sim_exemplo[1])} e vitória do {nome(fora)} em {pct(sim_exemplo[2])}: a simulação reproduz a conta exata, com uma pequena diferença de sorteio.</li>'
              f'<li>As três somam 100%. O <b>placar mais provável</b> é a maior célula '
              f'({int(np.argmax(P) // (MAX + 1))} x {int(np.argmax(P) % (MAX + 1))}, {pct(float(P.max()))}); ele pode não ser o do resultado mais provável, '
              f'porque a vitória se espalha por muitos placares diferentes enquanto o empate se concentra em poucos.</li></ul>')

    # 5. uma simulação completa
    T = len(times)
    idx = {t: i for i, t in enumerate(times)}
    rc, rf = restantes_rc
    rng = np.random.default_rng(SEMENTE_EXEMPLO)
    J = len(rc)
    g_c, g_f = np.zeros(J, dtype=int), np.zeros(J, dtype=int)
    for j in range(J):
        k = rng.choice(P_rest.shape[1], p=P_rest[j])
        g_c[j], g_f[j] = divmod(int(k), MAX + 1)
    pts, vit, gp, gc = (a.copy() for a in base)
    for j in range(J):
        a, b = rc[j], rf[j]
        gp[a] += g_c[j]; gc[a] += g_f[j]; gp[b] += g_f[j]; gc[b] += g_c[j]
        if g_c[j] > g_f[j]:
            pts[a] += 3; vit[a] += 1
        elif g_c[j] < g_f[j]:
            pts[b] += 3; vit[b] += 1
        else:
            pts[a] += 1; pts[b] += 1
    chave = pts.astype(np.int64) * 10**12 + vit.astype(np.int64) * 10**9 + (gp - gc + 1000).astype(np.int64) * 10**4 + gp.astype(np.int64)
    ordem = np.argsort(-chave)
    linhas_t = []
    for pos, t in enumerate(ordem, 1):
        linhas_t.append([str(pos), nome(times[t]), str(int(base[0][t])), f"+{int(pts[t] - base[0][t])}", f"<b>{int(pts[t])}</b>",
                         str(int(vit[t])), f"{int(gp[t] - gc[t]):+d}", str(int(gp[t]))])
    tabela_sim = tabela_html(["#", "time", "pontos hoje", "pontos nos 41 jogos simulados", "pontos finais", "vitórias", "saldo", "gols pró"],
                             linhas_t, ["num", "", "num", "num", "num", "num", "num", "num"])
    jogos_sim = "".join(f"<li>{nome(times[rc[j]])} <b>{g_c[j]} x {g_f[j]}</b> {nome(times[rf[j]])}</li>" for j in range(J))
    passo5 = (f'<p>Para cada um dos {J} jogos que faltam, o computador <b>sorteia um placar</b> da tabela de probabilidades desse jogo '
              f'(como a do {nome(casa)} x {nome(fora)} acima: um placar de 1 x 1 sai em {pct(P[1, 1])} das vezes, um 2 x 1 em {pct(P[2, 1])}, e assim por diante). '
              f'Cada placar vira pontos (vitória 3, empate 1, derrota 0), que se somam aos pontos de hoje. A tabela é ordenada por '
              f'<b>pontos, vitórias, saldo de gols e gols pró</b>. Abaixo, uma simulação completa (semente {SEMENTE_EXEMPLO}):</p>'
              f'<details><summary>Ver os {J} placares sorteados nessa simulação</summary><ul class="jogos-sim">{jogos_sim}</ul></details>'
              f'<div class="rolagem">{tabela_sim}</div>'
              f'<p class="nota">Esta é <b>uma</b> simulação, um campeonato possível. Ela não é uma previsão: outra semente dá outra tabela.</p>')

    # 6. repetir N vezes
    dist_js = {t: [float(dist.loc[t, str(p)]) for p in range(1, T + 1)] for t in dist.index}
    passo6 = (f'<p>Repetindo o sorteio <b>{milhar(n_sim)} vezes</b>, conta-se quantas vezes cada time terminou em cada posição. '
              f'A porcentagem é essa contagem dividida por {milhar(n_sim)}.</p>'
              f'<label class="seletor">Time: <select id="sel-dist">' +
              "".join(f'<option value="{t}"{" selected" if t == EXEMPLO[0] else ""}>{nome(t)}</option>' for t in sorted(dist.index, key=nome)) +
              '</select></label><div id="dist"></div><p class="nota" id="dist-txt"></p>')
    return {"passo1": passo1, "passo2": passo2, "passo3": passo3, "passo4": passo4, "passo5": passo5, "passo6": passo6,
            "dist_js": dist_js, "exemplo": {"lam": lam, "mu": mu, "pv": pv, "pe": pe, "pd": pd_}}


MODELO = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Verificação do modelo</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb;
  --ink: #0b0b0b; --ink-2: #52514e; --ink-3: #898781;
  --grade: #e1e0d9; --borda: rgba(11,11,11,0.10); --hover: rgba(11,11,11,0.05);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a;
  --c-casa: #2a78d6; --c-fora: #eb6834; --c-empate: #c9c8c0; --ok: #1baf7a; --erro: #c9462f;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19;
    --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #898781;
    --grade: #2c2c2a; --borda: rgba(255,255,255,0.10); --hover: rgba(255,255,255,0.06);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70;
    --c-casa: #3987e5; --c-fora: #d95926; --c-empate: #55544f; --ok: #199e70; --erro: #e06a52;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19;
  --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #898781;
  --grade: #2c2c2a; --borda: rgba(255,255,255,0.10); --hover: rgba(255,255,255,0.06);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70;
  --c-casa: #3987e5; --c-fora: #d95926; --c-empate: #55544f; --ok: #199e70; --erro: #e06a52;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px 48px; background: var(--page); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; line-height: 1.45; }
.pagina { max-width: 1120px; margin: 0 auto; }
.cartao { background: var(--surface); border: 1px solid var(--borda); border-radius: 12px; padding: 20px; margin-bottom: 16px; }
h1 { font-size: 20px; font-weight: 600; margin: 0 0 2px; }
h2 { font-size: 16px; font-weight: 600; margin: 0 0 4px; }
h3 { font-size: 14px; font-weight: 600; margin: 18px 0 6px; }
h4 { font-size: 13px; font-weight: 600; margin: 0 0 6px; color: var(--ink-2); }
.sub { color: var(--ink-2); font-size: 14px; margin: 0 0 12px; }
p { margin: 8px 0; font-size: 14px; }
.nota { color: var(--ink-3); font-size: 12px; margin: 10px 0 0; }
.cabecalho { display: grid; grid-template-columns: minmax(300px, 380px) 1fr; gap: 20px; align-items: start; }
.tres { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.duas { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
.peso-barras { display: grid; gap: 6px; margin: 10px 0 4px; }
.peso-barras div { display: grid; grid-template-columns: 44px 1fr 64px; gap: 8px; align-items: center; font-size: 13px; }
.peso-barras .trilho span { display: block; height: 12px; border-radius: 3px; background: var(--s1); }
.legenda { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--ink-2); margin: 12px 0 0; align-items: center; }
.legenda i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; margin-right: 5px; }
.legenda .tick { width: 2px; height: 12px; background: var(--ink); border-radius: 0; margin-right: 5px; display: inline-block; }
.c-casa { background: var(--c-casa); } .c-fora { background: var(--c-fora); } .c-empate { background: var(--c-empate); }
.placares { list-style: none; margin: 0; padding: 0; display: grid; gap: 2px; }
.placares li { display: grid; grid-template-columns: 46px 1fr 88px; align-items: center; gap: 8px; padding: 3px 4px; border-radius: 6px; }
.placares li:hover { background: var(--hover); }
.placar { font-size: 13px; font-weight: 600; color: var(--ink-2); font-variant-numeric: tabular-nums; white-space: nowrap; }
.trilho { position: relative; display: block; height: 14px; }
.barra { display: block; height: 14px; border-radius: 0 4px 4px 0; }
.marca { position: absolute; top: -2px; width: 2px; height: 18px; background: var(--ink); border-radius: 1px; }
.pct { font-size: 12px; text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.pct small { color: var(--ink-3); margin-left: 6px; font-size: 11px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grade); vertical-align: top; }
th { color: var(--ink-2); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.rolagem { overflow-x: auto; }
.resumo { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 12px 0; }
.kpi { background: var(--hover); border-radius: 10px; padding: 10px 12px; }
.kpi .v { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }
.kpi .l { font-size: 12px; color: var(--ink-2); }
.kpi .c { font-size: 11px; color: var(--ink-3); margin-top: 2px; }
.seletor { display: inline-flex; gap: 8px; align-items: center; font-size: 14px; margin: 6px 0; }
select { font: inherit; font-size: 14px; color: var(--ink); background: var(--surface); border: 1px solid var(--borda);
  border-radius: 8px; padding: 6px 10px; }
.sim { font-weight: 600; } .tag { display: inline-block; min-width: 22px; text-align: center; padding: 1px 6px; border-radius: 999px;
  font-size: 12px; font-weight: 600; border: 1px solid var(--borda); }
.tag.V { color: var(--ok); border-color: var(--ok); } .tag.D { color: var(--erro); border-color: var(--erro); }
.acerto { font-weight: 700; } .acerto.s { color: var(--ok); } .acerto.n { color: var(--ink-3); font-weight: 400; }
tr.futuro td { color: var(--ink-2); } tr.futuro td.real { background: var(--hover); }
.matriz td { text-align: center; padding: 6px 4px; } .matriz th { text-align: center; font-size: 12px; }
.matriz th:first-child { text-align: left; white-space: nowrap; }
.matriz td.cv { background: color-mix(in srgb, var(--c-casa) 22%, transparent); }
.matriz td.ce { background: color-mix(in srgb, var(--c-empate) 45%, transparent); }
.matriz td.cd { background: color-mix(in srgb, var(--c-fora) 22%, transparent); }
.matriz td.forte { font-weight: 700; outline: 2px solid var(--ink-2); outline-offset: -2px; }
.resultado { display: flex; gap: 2px; height: 12px; margin-top: 6px; }
.resultado div:first-child { border-radius: 6px 0 0 6px; } .resultado div:last-child { border-radius: 0 6px 6px 0; }
.vde { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font-size: 13px; margin: 6px 0 10px; }
.vde i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; margin-right: 5px; }
ul.lista { margin: 8px 0; padding-left: 20px; font-size: 14px; } ul.lista li { margin: 4px 0; }
details { margin: 8px 0; font-size: 13px; } summary { cursor: pointer; color: var(--ink-2); }
.jogos-sim { columns: 2 280px; list-style: none; padding: 0; font-size: 12px; color: var(--ink-2); }
.passo { display: flex; gap: 10px; align-items: baseline; margin: 22px 0 4px; }
.passo .n { flex: none; width: 24px; height: 24px; border-radius: 50%; background: var(--hover); border: 1px solid var(--borda);
  display: inline-flex; align-items: center; justify-content: center; font-size: 13px; font-weight: 600; }
.passo h3 { margin: 0; }
#dist { display: grid; grid-template-columns: repeat(20, 1fr); gap: 3px; align-items: end; height: 150px; margin-top: 10px; }
#dist div { display: flex; flex-direction: column; justify-content: flex-end; align-items: center; height: 100%; font-size: 10px; color: var(--ink-3); }
#dist .b { width: 100%; background: var(--s1); border-radius: 3px 3px 0 0; min-height: 1px; }
#dist .p { margin-bottom: 2px; font-variant-numeric: tabular-nums; }
#dist-nums { display: grid; grid-template-columns: repeat(20, 1fr); gap: 3px; font-size: 10px; color: var(--ink-2); text-align: center; }
[hidden] { display: none; }
@media (max-width: 820px) { .cabecalho { grid-template-columns: 1fr; } .tres { grid-template-columns: 1fr; } .duas { grid-template-columns: 1fr; } }
@media (max-width: 560px) { #dist { height: 110px; } #dist .p { display: none; } #dist-nums { font-size: 8px; } }
</style>
</head>
<body>
<main class="pagina">

<section class="cartao">
  <h1>Verificação do modelo de previsão de 2026</h1>
  <p class="sub">__SUB__</p>
  <div class="cabecalho">
    <div>
      <h2>Temporadas usadas</h2>
      __TEMPORADAS__
    </div>
    <div>
      <h2>Os __TOP__ placares mais frequentes em cada temporada passada</h2>
      <p class="sub">Barra = frequência real; traço preto = frequência que o modelo esperava para o mesmo placar (prevendo cada jogo só com dados anteriores a ele).
        Placares escritos como mandante x visitante.</p>
      <div class="tres">__TOP_PASSADAS__</div>
      <div class="legenda">
        <span><i class="c-casa"></i>vitória do mandante</span><span><i class="c-empate"></i>empate</span><span><i class="c-fora"></i>vitória do visitante</span>
        <span><span class="tick"></span>esperado pelo modelo</span>
      </div>
    </div>
  </div>
</section>

<section class="cartao">
  <h2>Temporada 2026 até agora (__JOGOS26__ jogos disputados)</h2>
  <p class="sub">__SUB26__</p>
  <div class="cabecalho">
    <div>
      <h3 style="margin-top:0">Os __TOP__ placares mais frequentes</h3>
      __TOP26__
    </div>
    <div>
      <h3 style="margin-top:0">Quanto o modelo se aproxima da realidade (nos __JOGOS26__ jogos de 2026)</h3>
      __KPIS26__
      <p class="nota">Cada jogo foi previsto sem enxergar o próprio resultado: o modelo usa só os jogos anteriores àquela data mais as três temporadas passadas
        (nos primeiros jogos do ano, quase só o passado). O "placar mais provável" quase nunca passa de 15%: acertá-lo é raro mesmo com o modelo correto.</p>
    </div>
  </div>
</section>

<section class="cartao" id="times">
  <h2>Jogos de um time: real × modelo</h2>
  <p class="sub">Escolha um time. Cada jogo foi simulado <b>__N_SIM_TXT__ vezes</b>. Nos jogos já disputados, a previsão é feita sem ver o resultado (só com dados anteriores àquele jogo) e
    comparada com o placar real. Nos jogos que faltam, o placar oficial fica em branco e as simulações são as da rodada principal do modelo atual.</p>
  <label class="seletor">Time: <select id="sel-time"></select></label>
  <div class="resumo" id="resumo-time"></div>
  <div class="rolagem"><table id="tab-time"><thead><tr>
    <th>Data</th><th>Jogo</th><th class="num">Placar real</th><th class="num">Placar mais frequente nas simulações (% das simulações)</th>
    <th>Chances do time nas simulações: V / E / D</th><th>Resultado real</th><th>Resultado mais provável</th><th>Acertou o placar</th><th>Acertou o resultado</th>
  </tr></thead><tbody></tbody></table></div>
  <p class="nota"><b>Por que o placar e o resultado podem parecer contraditórios:</b> o "placar mais frequente" é <i>uma</i> célula da tabela (por exemplo 1 x 1, que é um empate), enquanto
    o "resultado mais provável" soma <i>todos</i> os placares de cada tipo: a vitória se espalha por muitos placares (1x0, 2x0, 2x1, 3x1…) e, somada, pode superar o empate mesmo
    sendo cada placar de vitória menos provável que o 1 x 1. Quando as duas maiores chances estão a menos de 5 pontos percentuais, a linha avisa <b>equilibrado</b>:
    nesses jogos o "resultado mais provável" é praticamente um empate técnico e não deve ser lido como uma previsão firme.
    "V/E/D" são do ponto de vista do time escolhido. Jogos já disputados: os __N_SIM_TXT__ placares são sorteados da tabela de probabilidades prevista antes do jogo; jogos que faltam:
    as simulações do modelo principal. Rodadas dos jogos que faltam: inferidas pela ordem dos jogos (o ESPN não informa o número).</p>
</section>

<section class="cartao" id="como">
  <h2>Como o modelo chega a um placar, a V/E/D e à classificação final</h2>
  <p class="sub">Exemplo com números reais do modelo atual: __EXEMPLO__, jogo que ainda falta.</p>

  <div class="passo"><span class="n">1</span><h3>Quantos gols cada time deve fazer (λ e μ)</h3></div>
  <p>Ataque e defesa vêm dos gols da temporada atual e das três anteriores (pesos 1; 0,5; 0,25; 0,125), divididos pela média da liga. Para não superestimar o que poucos jogos mostram, cada time recebe também
    <b>10 jogos fictícios</b> de desempenho médio (encolhimento): quem tem pouco histórico é puxado para a média, e quem tem muitos jogos quase não muda.
    Um ataque de 1,00 marca como o time médio;
    uma defesa de 1,00 sofre como o time médio (defesa menor que 1 é melhor). Os gols esperados do jogo são a combinação do ataque de um time com a defesa do outro, vezes a média da liga em casa ou fora:</p>
  __PASSO1__

  <div class="passo"><span class="n">2</span><h3>Distribuição de Poisson: a chance de cada número de gols</h3></div>
  <p>Gols são eventos raros que podem acontecer a qualquer momento do jogo. A distribuição de Poisson dá a chance de o time fazer exatamente <i>k</i> gols sabendo só a média esperada:
    <b>P(k) = e<sup>−média</sup> × média<sup>k</sup> / k!</b>. Por exemplo, P(0 gols do {casa}) = e<sup>−λ</sup>.</p>
  __PASSO2__

  <div class="passo"><span class="n">3</span><h3>Tabela de placares: multiplicar os dois lados</h3></div>
  <p>Os gols dos dois times são tratados como independentes (os dados mostram que isso é razoável: o ajuste de dependência dos placares baixos, o ρ do Dixon-Coles, ficou em zero).
    Assim, a chance de um placar é o produto das chances de cada lado:</p>
  __PASSO3__

  <div class="passo"><span class="n">4</span><h3>Vitória, empate e derrota (V/E/D)</h3></div>
  __PASSO4__

  <div class="passo"><span class="n">5</span><h3>Classificação final: sortear um campeonato</h3></div>
  __PASSO5__

  <div class="passo"><span class="n">6</span><h3>Repetir um milhão de vezes: a chance de cada posição</h3></div>
  __PASSO6__
</section>

<p class="nota">__RODAPE__</p>
</main>
<script>
const JOGOS = __JOGOS_JSON__;
const TIMES = __TIMES_JSON__;
const DIST = __DIST_JSON__;
const N_SIM = __N_SIM__;
const pct = (v, c = 1) => (v * 100).toFixed(c).replace(".", ",") + "%";
const selTime = document.getElementById("sel-time");
for (const t of TIMES) { const o = document.createElement("option"); o.value = t.k; o.textContent = t.n; selTime.appendChild(o); }
const nomes = Object.fromEntries(TIMES.map(t => [t.k, t.n]));
const tag = r => { const s = document.createElement("span"); s.className = "tag " + r; s.textContent = r; return s; };
function celula(tr, conteudo, cls) {
  const td = document.createElement("td"); if (cls) td.className = cls;
  if (conteudo instanceof Node) td.appendChild(conteudo); else td.textContent = conteudo;
  tr.appendChild(td); return td;
}
function resultado(gx, gy, casa) { const d = gx - gy; const r = d === 0 ? "E" : (d > 0) === casa ? "V" : "D"; return r; }
function kpi(v, l, c) {
  const d = document.createElement("div"); d.className = "kpi";
  const a = document.createElement("div"); a.className = "v"; a.textContent = v;
  const b = document.createElement("div"); b.className = "l"; b.textContent = l;
  d.appendChild(a); d.appendChild(b);
  if (c) { const e = document.createElement("div"); e.className = "c"; e.textContent = c; d.appendChild(e); }
  return d;
}
function desenharTime() {
  const t = selTime.value;
  const jogos = JOGOS.filter(j => j.h === t || j.a === t).sort((a, b) => a.t - b.t);
  const corpo = document.querySelector("#tab-time tbody"); corpo.textContent = "";
  let n = 0, exato = 0, res = 0, ptsR = 0, ptsE = 0, gR = 0, gE = 0, gcR = 0, gcE = 0, esperadoExato = 0;
  for (const j of jogos) {
    const casa = j.h === t, adv = casa ? j.a : j.h;
    const pV = casa ? j.v : j.d, pD = casa ? j.d : j.v;
    const tr = document.createElement("tr"); if (!j.r) tr.className = "futuro";
    celula(tr, j.d8 + (j.rod ? " · rodada " + j.rod : ""));
    celula(tr, casa ? nomes[t] + " x " + nomes[adv] : nomes[adv] + " x " + nomes[t]);
    celula(tr, j.r ? j.r[0] + " x " + j.r[1] : "", "num real");
    celula(tr, j.m[0] + " x " + j.m[1] + " (" + pct(j.pm) + ")", "num");
    celula(tr, pct(pV, 0) + " / " + pct(j.e, 0) + " / " + pct(pD, 0));
    const ps = [["V", pV], ["E", j.e], ["D", pD]].sort((a, b) => b[1] - a[1]);     // do ponto de vista do time
    const prevTime = ps[0][0], equilibrado = ps[0][1] - ps[1][1] < 0.05;
    const cel = document.createElement("span");
    cel.appendChild(tag(prevTime));
    cel.appendChild(document.createTextNode(" " + pct(ps[0][1], 0) + (equilibrado ? " · equilibrado (" + ps[1][0] + " " + pct(ps[1][1], 0) + ")" : "")));
    if (j.r) {
      const real = resultado(j.r[0], j.r[1], casa);
      celula(tr, tag(real)); celula(tr, cel);
      const ex = j.r[0] === j.m[0] && j.r[1] === j.m[1], rs = real === prevTime;
      const a1 = document.createElement("span"); a1.className = "acerto " + (ex ? "s" : "n"); a1.textContent = ex ? "sim" : "não";
      const a2 = document.createElement("span"); a2.className = "acerto " + (rs ? "s" : "n"); a2.textContent = rs ? "sim" : "não";
      celula(tr, a1); celula(tr, a2);
      n++; exato += ex; res += rs; esperadoExato += j.pm;
      ptsR += real === "V" ? 3 : real === "E" ? 1 : 0; ptsE += 3 * pV + j.e;
      gR += casa ? j.r[0] : j.r[1]; gcR += casa ? j.r[1] : j.r[0];
      gE += casa ? j.lam : j.mu; gcE += casa ? j.mu : j.lam;
    } else { celula(tr, ""); celula(tr, cel); celula(tr, ""); celula(tr, ""); }
    corpo.appendChild(tr);
  }
  const r = document.getElementById("resumo-time"); r.textContent = "";
  const falta = jogos.length - n;
  r.appendChild(kpi(n + " + " + falta, "jogos disputados + a jogar"));
  r.appendChild(kpi(exato + " de " + n, "placares acertados", n ? pct(exato / n, 0) + " dos jogos; o modelo esperava acertar " + pct(esperadoExato / n, 0) : ""));
  r.appendChild(kpi(res + " de " + n, "resultados V/E/D acertados", n ? pct(res / n, 0) + " dos jogos" : ""));
  r.appendChild(kpi(ptsR + " × " + ptsE.toFixed(1).replace(".", ","), "pontos reais × esperados pelo modelo", "diferença " + (ptsR - ptsE >= 0 ? "+" : "") + (ptsR - ptsE).toFixed(1).replace(".", ",")));
  r.appendChild(kpi(gR + " × " + gE.toFixed(1).replace(".", ","), "gols marcados reais × esperados", "gols sofridos: " + gcR + " × " + gcE.toFixed(1).replace(".", ",")));
}
selTime.addEventListener("change", desenharTime);
selTime.value = "Gremio"; desenharTime();

const selDist = document.getElementById("sel-dist");
function desenharDist() {
  const t = selDist.value, p = DIST[t];
  const caixa = document.getElementById("dist"); caixa.textContent = "";
  const max = Math.max(...p);
  p.forEach((v, i) => {
    const col = document.createElement("div"); col.title = (i + 1) + "º lugar: " + pct(v, 2);
    const rot = document.createElement("span"); rot.className = "p"; rot.textContent = v >= 0.005 ? (v * 100).toFixed(0) : "";
    const b = document.createElement("span"); b.className = "b"; b.style.height = (v / max * 100 * 0.82) + "%";
    col.appendChild(rot); col.appendChild(b); caixa.appendChild(col);
  });
  let nums = document.getElementById("dist-nums");
  if (!nums) { nums = document.createElement("div"); nums.id = "dist-nums"; caixa.after(nums); }
  nums.textContent = "";
  for (let i = 1; i <= p.length; i++) { const s = document.createElement("span"); s.textContent = i + "º"; nums.appendChild(s); }
  const melhor = p.indexOf(max) + 1, titulo = p[0], z4 = p.slice(16).reduce((a, b) => a + b, 0);
  document.getElementById("dist-txt").textContent = nomes[t] + ": posição mais frequente = " + melhor + "º lugar (" + pct(max) + "); título " + pct(titulo) +
    "; entre os 4 últimos " + pct(z4) + ". Cada barra é o número de simulações em que o time terminou naquela posição, dividido por " +
    N_SIM.toLocaleString("pt-BR") + ". Os números sobre as barras estão em %.";
}
if (selDist) { selDist.addEventListener("change", desenharDist); desenharDist(); }
</script>
</body>
</html>
"""


def main():
    df, extra = carregar_jogos()
    lam_all, mu_all = previsoes_as_cegas(df)
    temporada = df["temporada"].to_numpy()
    P_all = {}

    # ---------------- temporadas passadas e 2026 ----------------
    estat = {}
    for s in ANTERIORES + [TEMPORADA]:
        idx = np.where(temporada == s)[0]
        P = m.tabela_placares(lam_all[idx], mu_all[idx], 0.0)
        P_all[s] = (idx, P)
        estat[s] = estatistica_temporada(df, idx, P)
    n26 = estat[TEMPORADA]["jogos"]
    escala = max(r[k] for s in ANTERIORES + [TEMPORADA] for r in estat[s]["top"] for k in ("obs", "esp")) * 1.05

    par = pd.read_csv(PASTA / "dados" / "parametros_modelo.csv").iloc[0]
    forcas = pd.read_csv(PASTA / "dados" / "forcas_times.csv", index_col=0)
    dist = pd.read_csv(PASTA / "dados" / "distribuicao_posicoes.csv", index_col="time")

    # ---------------- cabeçalho: temporadas e pesos ----------------
    linhas_temp, barras = [], ""
    equiv = 0.0
    for s in ANTERIORES + [TEMPORADA]:
        e = estat[s]
        peso = PESO ** (TEMPORADA - s)
        equiv += peso * e["jogos"]
        linhas_temp.append([f"<b>{s}</b>" + (" (em andamento)" if s == TEMPORADA else ""), milhar(e["jogos"]), pct(peso, 1 if peso < 1 else 0),
                            num(e["gols_casa"], 2) + " × " + num(e["gols_fora"], 2),
                            f'{pct(e["vit_casa"], 0)} / {pct(e["empates"], 0)} / {pct(e["vit_fora"], 0)}'])
        barras += (f'<div><b>{s}</b><span class="trilho"><span style="width:{peso * 100:.1f}%"></span></span>'
                   f'<span class="pct">peso {num(peso, 3).rstrip("0").rstrip(",")}</span></div>')
    total = sum(estat[s]["jogos"] for s in ANTERIORES + [TEMPORADA])
    com_historico = set()
    for s in ANTERIORES:
        com_historico |= set(df.loc[temporada == s, "mandante"]) | set(df.loc[temporada == s, "visitante"])
    novatos = sorted((set(df.loc[temporada == TEMPORADA, "mandante"]) | set(df.loc[temporada == TEMPORADA, "visitante"])) - com_historico)
    temporadas_html = (
        tabela_html(["temporada", "jogos", "peso", "gols/jogo (casa × fora)", "V / E / D do mandante"], linhas_temp, ["", "num", "num", "num", "num"])
        + f'<div class="peso-barras">{barras}</div>'
        + f'<p class="nota">Peso de cada jogo no cálculo de ataque e defesa: 1 na temporada atual, 0,5 na anterior, 0,25 na retrasada, 0,125 na de três anos atrás. '
          f'São {milhar(total)} jogos reais, que equivalem a {num(equiv, 1)} jogos de informação para a liga toda '
          f'(por time, o Grêmio tem 34 jogos de 2026 + 33,25 equivalentes do passado = 67,25). Estaduais, Copa e Libertadores não entram. '
          f'<b>Sem histórico na Série A em 2023-2025:</b> {", ".join(nome(t) for t in novatos) or "nenhum time"} (só os jogos de 2026, cerca de 34 de informação). '
          f'Por isso o modelo soma 10 jogos fictícios de desempenho médio a todos os times, o que pesa mais nesses.</p>')

    top_passadas = "".join(
        f'<div><h4>{s} · peso {num(PESO ** (TEMPORADA - s), 3).rstrip("0").rstrip(",")} · {milhar(estat[s]["jogos"])} jogos</h4>{lista_top(estat[s]["top"], escala)}</div>'
        for s in ANTERIORES)

    # ---------------- 2026: top e acertos (previsão às cegas) ----------------
    idx26, P26 = P_all[TEMPORADA]
    x26 = df["gols_mandante"].to_numpy()[idx26]
    y26 = df["gols_visitante"].to_numpy()[idx26]
    meta = json.loads((PASTA / "dados" / "metadados_modelo_principal.json").read_text(encoding="utf-8"))
    n_sim = meta["n_simulacoes"]
    # n_sim placares sorteados da previsão de cada jogo já disputado (feita só com dados anteriores a ele). Sortear
    # n_sim vezes e contar equivale a uma multinomial, que o numpy faz de uma vez.
    rng_sim = np.random.default_rng(SEMENTE_SIM)
    mod26 = []
    for i in range(len(idx26)):
        p = P26[i].ravel()
        mod26.append(resumo_sim(rng_sim.multinomial(n_sim, p / p.sum()), n_sim))
    ex_ok = np.mean([(mx == x26[i] and my == y26[i]) for i, (mx, my, *_ ) in enumerate(mod26)])
    prev_res = np.array([int(np.argmax([v, e, d])) for (_, _, _, v, e, d) in mod26])      # 0 casa, 1 empate, 2 fora
    real_res = np.where(x26 > y26, 0, np.where(x26 == y26, 1, 2))
    res_ok = float((prev_res == real_res).mean())
    sempre_casa = float((real_res == 0).mean())
    ordenadas = np.sort(np.array([[v, e, d] for (_, _, _, v, e, d) in mod26]), axis=1)
    claro = (ordenadas[:, 2] - ordenadas[:, 1]) >= 0.05                    # favorito a 5+ pontos do segundo colocado
    acerto_claro, acerto_equil = float((prev_res == real_res)[claro].mean()), float((prev_res == real_res)[~claro].mean())
    esp_exato = float(np.mean([p for (_, _, p, *_ ) in mod26]))
    e26 = estat[TEMPORADA]
    kpis = (
        '<div class="resumo">'
        f'<div class="kpi"><div class="v">{pct(ex_ok)}</div><div class="l">placares acertados em cheio (placar mais frequente nas simulações)</div><div class="c">o modelo esperava acertar {pct(esp_exato)}</div></div>'
        f'<div class="kpi"><div class="v">{pct(res_ok, 0)}</div><div class="l">resultados V/E/D acertados (resultado mais provável)</div><div class="c">sempre apostar no mandante acertaria {pct(sempre_casa, 0)}. Com favorito claro (5+ pontos de vantagem, {int(claro.sum())} jogos): {pct(acerto_claro, 0)}; jogos equilibrados ({int((~claro).sum())}): {pct(acerto_equil, 0)}</div></div>'
        f'<div class="kpi"><div class="v">{pct(e26["vit_casa"], 0)} / {pct(e26["empates"], 0)}</div><div class="l">vitória do mandante / empates reais</div><div class="c">o modelo previa {pct(e26["esp_vit_casa"], 0)} / {pct(e26["esp_empates"], 0)}</div></div>'
        '</div>')
    sub26 = (f'Disputados até {meta["dados_ate"]}. Os dados de 2026 vêm do football-data'
             + (" e, para " + "; ".join(f"{nome(j['mandante'])} {j['gols_mandante']} x {j['gols_visitante']} {nome(j['visitante'])}" for j in extra)
                + ", do ESPN (ainda não estava no football-data)" if extra else "") + f'. Faltam {meta["jogos_restantes"]} jogos.')

    # ---------------- jogos para o seletor ----------------
    jogos_json = []
    datas = df["data"].to_numpy()
    for k, i in enumerate(idx26):
        gx, gy, pm, v, e, d = mod26[k]
        dd = pd.Timestamp(datas[i])
        jogos_json.append({"h": df["mandante"].iat[i], "a": df["visitante"].iat[i], "t": int(dd.value // 10**9), "d8": f"{dd:%d/%m}",
                           "r": [int(x26[k]), int(y26[k])], "m": [gx, gy], "pm": pm, "v": v, "e": e, "d": d,
                           "lam": float(lam_all[i]), "mu": float(mu_all[i]), "rod": None})
    # jogos que faltam: modelo atual (forças finais), datas e rodadas do ESPN
    times = sorted(set(df.loc[temporada == TEMPORADA, "mandante"]) | set(df.loc[temporada == TEMPORADA, "visitante"]))
    idx_t = {t: i for i, t in enumerate(times)}
    jogados = set(zip(df.loc[temporada == TEMPORADA, "mandante"], df.loc[temporada == TEMPORADA, "visitante"]))
    restantes = [(a, b) for a in times for b in times if a != b and (a, b) not in jogados]
    agenda = carregar_agenda()
    rodadas = atribuir_rodadas(restantes, agenda)
    mc, mf, rho = float(par["media_casa"]), float(par["media_fora"]), float(par["rho"])
    lam_r = np.array([forcas.loc[a, "ataque"] * forcas.loc[b, "defesa"] * mc for a, b in restantes])
    mu_r = np.array([forcas.loc[b, "ataque"] * forcas.loc[a, "defesa"] * mf for a, b in restantes])
    P_r = m.tabela_placares(lam_r, mu_r, rho)
    cont_rest = contagens_do_csv(restantes, n_sim)
    for k, (a, b) in enumerate(restantes):
        gx, gy, pm, v, e, d = resumo_sim(cont_rest[(a, b)], n_sim)
        quando = agenda.get((a, b))
        quando = quando - dt.timedelta(hours=3) if quando else None           # UTC -> Brasília
        jogos_json.append({"h": a, "a": b, "t": int(pd.Timestamp(quando).value // 10**9) if quando else 4_000_000_000 + k,
                           "d8": f"{quando:%d/%m}" if quando else "a definir", "r": None, "m": [gx, gy], "pm": pm,
                           "v": v, "e": e, "d": d, "lam": float(lam_r[k]), "mu": float(mu_r[k]), "rod": rodadas.get((a, b))})
    times_json = [{"k": t, "n": nome(t)} for t in sorted(times, key=nome)]

    # ---------------- explicação ----------------
    base = [np.zeros(len(times)) for _ in range(4)]                  # pts, vit, gp, gc
    for i in idx26:
        a, b = idx_t[df["mandante"].iat[i]], idx_t[df["visitante"].iat[i]]
        gx, gy = int(df["gols_mandante"].iat[i]), int(df["gols_visitante"].iat[i])
        base[2][a] += gx; base[3][a] += gy; base[2][b] += gy; base[3][b] += gx
        if gx > gy:
            base[0][a] += 3; base[1][a] += 1
        elif gx < gy:
            base[0][b] += 3; base[1][b] += 1
        else:
            base[0][a] += 1; base[0][b] += 1
    rc = np.array([idx_t[a] for a, _ in restantes])
    rf = np.array([idx_t[b] for _, b in restantes])
    sim_ex = resumo_sim(cont_rest[EXEMPLO], n_sim)[3:]
    exp = secao_poisson(forcas, (mc, mf, rho), sim_ex, times, base, (rc, rf), P_r.reshape(len(restantes), -1), n_sim, dist, df)

    rodape = (f'Gerado em {dt.datetime.now():%d/%m/%Y %H:%M} por grafico_verificacao.py · simulação principal: {milhar(n_sim)} simulações, semente {meta["semente"]}, '
              f'ρ = {num(rho, 3)} · dados até {meta["dados_ate"]}. A previsão "às cegas" dos jogos já disputados usa as mesmas regras do modelo atual '
              f'(10 jogos fictícios de encolhimento, ρ = 0).')
    saida = (MODELO
             .replace("__SUB__", f"Previsão de 2026 feita com {len(ANTERIORES)} temporadas anteriores + a atual. Página de conferência: o que entra no modelo, "
                                 f"como ele se saiu nos jogos já disputados e como cada número é calculado.")
             .replace("__TEMPORADAS__", temporadas_html).replace("__TOP_PASSADAS__", top_passadas)
             .replace("__TOP26__", lista_top(e26["top"], escala)).replace("__KPIS26__", kpis)
             .replace("__SUB26__", html.escape(sub26)).replace("__JOGOS26__", str(n26)).replace("__TOP__", str(TOP))
             .replace("__EXEMPLO__", f"{nome(EXEMPLO[0])} x {nome(EXEMPLO[1])}")
             .replace("__PASSO1__", exp["passo1"]).replace("__PASSO2__", exp["passo2"]).replace("__PASSO3__", exp["passo3"])
             .replace("__PASSO4__", exp["passo4"]).replace("__PASSO5__", exp["passo5"]).replace("__PASSO6__", exp["passo6"])
             .replace("{casa}", nome(EXEMPLO[0]))
             .replace("__RODAPE__", html.escape(rodape))
             .replace("__JOGOS_JSON__", json.dumps(jogos_json, ensure_ascii=False))
             .replace("__TIMES_JSON__", json.dumps(times_json, ensure_ascii=False))
             .replace("__DIST_JSON__", json.dumps(exp["dist_js"], ensure_ascii=False))
             .replace("__N_SIM_TXT__", milhar(n_sim))
             .replace("__N_SIM__", str(n_sim)))
    SAIDA.parent.mkdir(exist_ok=True)
    SAIDA.write_text(saida, encoding="utf-8")
    print(f"Página salva em {SAIDA}")
    print(f"2026: {n26} jogos disputados; placar acertado {pct(ex_ok)}, V/E/D {pct(res_ok, 0)}; "
          f"{len(restantes)} jogos a jogar; exemplo {EXEMPLO[0]} x {EXEMPLO[1]}: λ={exp['exemplo']['lam']:.2f} μ={exp['exemplo']['mu']:.2f} "
          f"V/E/D {pct(exp['exemplo']['pv'])}/{pct(exp['exemplo']['pe'])}/{pct(exp['exemplo']['pd'])}")


if __name__ == "__main__":
    main()
