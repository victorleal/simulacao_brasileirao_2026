"""
Gráfico do próximo jogo de um time: probabilidade de cada placar, histograma de gols de cada lado
e chance de vitória/empate/derrota. Usa o mesmo modelo de simulacao_final.py (Poisson +
Dixon-Coles, força dos times com a temporada atual e as 3 anteriores).

Lê dados/forcas_times.csv e dados/parametros_modelo.csv (gerados por simulacao_final.py).
O próximo adversário e o mando vêm da agenda do ESPN (a mesma fonte de coletar_outras_competicoes.py);
também podem ser informados à mão. Escreve graficos/jogo_<time>.html. Só usa a biblioteca padrão.

Como rodar:
    python grafico_proximo_jogo.py                          # próximo jogo do Corinthians
    python grafico_proximo_jogo.py Gremio                   # próximo jogo de outro time
    python grafico_proximo_jogo.py Corinthians Botafogo RJ casa   # adversário e mando à mão
"""

import csv
import datetime as dt
import html
import json
import math
import sys
import urllib.request
from pathlib import Path

from coletar_outras_competicoes import nome_brasileirao

PASTA = Path(__file__).resolve().parent
ARQ_FORCAS = PASTA / "dados" / "forcas_times.csv"
ARQ_PARAMETROS = PASTA / "dados" / "parametros_modelo.csv"
ARQ_FORCAS_MODELOS = PASTA / "dados" / "forcas_times_modelos.csv"     # gerado por experimentos/forcas_do_mercado.py
ARQ_META_MODELOS = PASTA / "dados" / "metadados_modelos.json"
ARQ_META_PRINCIPAL = PASTA / "dados" / "metadados_modelo_principal.json"
SERIES = ["s1", "s2", "s3", "s4"]   # cores dos modelos, em ordem fixa (a 1ª é a do modelo principal)
PASTA_SAIDA = PASTA / "graficos"
URL_AGENDA = "https://site.api.espn.com/apis/site/v2/sports/soccer/bra.1/scoreboard?dates={ano}{mes:02d}&limit=1000"

MAX_GOLS = 10      # tabela de placares de 0 a MAX_GOLS gols para cada lado
GOLS_MOSTRADOS = 6  # histograma de 0 a 5 gols, mais a barra "6+"
N_PLACARES = 8      # quantos placares listar

# geometria dos SVGs (unidades do viewBox)
W = 680


def pct(v, casas=1):
    """0,263 -> '26,3%' (formato brasileiro)."""
    if v * 100 < 0.05:
        return "<0,1%"
    return f"{v * 100:.{casas}f}".replace(".", ",") + "%"


# ----------------------------------------------------------------------
# MODELO
# ----------------------------------------------------------------------
def carregar_modelo():
    forcas = {}
    with open(ARQ_FORCAS, encoding="utf-8") as f:
        leitor = csv.reader(f)
        next(leitor)
        for linha in leitor:
            forcas[linha[0]] = (float(linha[1]), float(linha[2]))   # (ataque, defesa)
    with open(ARQ_PARAMETROS, encoding="utf-8") as f:
        p = next(csv.DictReader(f))
    return forcas, float(p["media_casa"]), float(p["media_fora"]), float(p["rho"])


def tabela_placares(lam, mu, rho):
    """P[x][y] = probabilidade de o jogo terminar x a y (mandante x visitante): Poisson + Dixon-Coles."""
    pmf = lambda l: [math.exp(-l) * l ** k / math.factorial(k) for k in range(MAX_GOLS + 1)]
    pl, pm = pmf(lam), pmf(mu)
    P = [[pl[x] * pm[y] for y in range(MAX_GOLS + 1)] for x in range(MAX_GOLS + 1)]
    P[0][0] *= 1 - lam * mu * rho
    P[0][1] *= 1 + lam * rho
    P[1][0] *= 1 + mu * rho
    P[1][1] *= 1 - rho
    total = sum(map(sum, P))
    return [[v / total for v in linha] for linha in P]


# ----------------------------------------------------------------------
# AGENDA
# ----------------------------------------------------------------------
def proximo_jogo(time):
    """Primeiro jogo ainda não realizado do time no Brasileirão: (mandante, visitante, data_utc)."""
    hoje = dt.date.today()
    jogos = []
    for deslocamento in range(3):
        mes_total = hoje.year * 12 + (hoje.month - 1) + deslocamento
        ano, mes = divmod(mes_total, 12)
        req = urllib.request.Request(URL_AGENDA.format(ano=ano, mes=mes + 1), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            eventos = json.load(r).get("events", [])
        for ev in eventos:
            if ev["status"]["type"]["completed"]:
                continue
            lados = {c["homeAway"]: nome_brasileirao(c["team"]["displayName"]) for c in ev["competitions"][0]["competitors"]}
            if time in lados.values():
                jogos.append((ev["date"], lados["home"], lados["away"]))
    if not jogos:
        raise SystemExit(f"Nenhum jogo agendado encontrado para {time}. Informe o adversário à mão "
                         f"(ver instruções no topo do arquivo).")
    data, casa, fora = min(jogos)
    return casa, fora, dt.datetime.strptime(data, "%Y-%m-%dT%H:%MZ")


# ----------------------------------------------------------------------
# SVGs
# ----------------------------------------------------------------------
def linhas_json(linhas):
    """Linhas do tooltip: [[nome, valor, classe_de_cor], ...] como atributo HTML."""
    return html.escape(json.dumps(linhas, ensure_ascii=False), quote=True)


def svg_histograma(nome_time, nome_adv, pt, pa):
    """Barras agrupadas: probabilidade de cada time marcar 0, 1, ..., 5 e 6+ gols."""
    H, ESQ, DIR, TOPO, BASE = 280, 46, 12, 22, 46
    n = GOLS_MOSTRADOS + 1
    slot = (W - ESQ - DIR) / n
    alt_plot = H - TOPO - BASE
    dist_t = pt[:GOLS_MOSTRADOS] + [sum(pt[GOLS_MOSTRADOS:])]
    dist_a = pa[:GOLS_MOSTRADOS] + [sum(pa[GOLS_MOSTRADOS:])]
    teto, passo = 0.05, 0.05
    while teto < max(dist_t + dist_a) * 1.15:
        teto += passo
    y_de = lambda v: TOPO + alt_plot * (1 - v / teto)
    base_y = TOPO + alt_plot
    partes = []

    v = 0.0
    while v <= teto + 1e-9:
        y = y_de(v)
        partes.append(f'<line class="{"eixo" if v == 0 else "grade"}" x1="{ESQ}" x2="{W - DIR}" y1="{y:.2f}" y2="{y:.2f}"/>')
        partes.append(f'<text class="tick" x="{ESQ - 8}" y="{y + 4:.2f}" text-anchor="end">{int(round(v * 100))}%</text>')
        v += passo

    topo_t, topo_a = dist_t.index(max(dist_t)), dist_a.index(max(dist_a))
    for k in range(n):
        rotulo_gols = f"{k}" if k < GOLS_MOSTRADOS else f"{GOLS_MOSTRADOS}+"
        cx = ESQ + k * slot + slot / 2
        linhas = [[nome_time, pct(dist_t[k]), "c-time"], [nome_adv, pct(dist_a[k]), "c-adv"]]
        partes.append(f'<g class="alvo" tabindex="0" role="img" '
                      f'aria-label="{html.escape(f"{rotulo_gols} gols: {nome_time} {pct(dist_t[k])}, {nome_adv} {pct(dist_a[k])}")}" '
                      f'data-titulo="{rotulo_gols} gol{"" if k == 1 else "s"}" data-linhas="{linhas_json(linhas)}">'
                      f'<rect class="hit" x="{ESQ + k * slot:.2f}" y="{TOPO}" width="{slot:.2f}" height="{alt_plot}"/>')
        for lado, dist, classe, deslocamento, destaque in (
                ("time", dist_t, "c-time", -23, topo_t), ("adv", dist_a, "c-adv", 1, topo_a)):
            x = cx + deslocamento
            h = base_y - y_de(dist[k])
            if h >= 0.5:
                r = min(4, h, 11)
                y = y_de(dist[k])
                partes.append(f'<path class="barra {classe}" d="M{x:.2f},{base_y:.2f} V{y + r:.2f} Q{x:.2f},{y:.2f} {x + r:.2f},{y:.2f} '
                              f'H{x + 22 - r:.2f} Q{x + 22:.2f},{y:.2f} {x + 22:.2f},{y + r:.2f} V{base_y:.2f} Z"/>')
            if k == destaque:  # rótulo só no ponto mais provável de cada time; abre para fora para não colidir
                ancora, xr = ("end", x + 17) if lado == "time" else ("start", x + 5)
                partes.append(f'<text class="valor" x="{xr:.2f}" y="{y_de(dist[k]) - 6:.2f}" text-anchor="{ancora}">{pct(dist[k])}</text>')
        partes.append(f'<text class="tick" x="{cx:.2f}" y="{base_y + 17:.2f}" text-anchor="middle">{rotulo_gols}</text></g>')
    partes.append(f'<text class="tick" x="{ESQ + (W - ESQ - DIR) / 2:.2f}" y="{base_y + 36:.2f}" text-anchor="middle">gols marcados no jogo</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="group" aria-label="Histograma de gols de cada time">' + "".join(partes) + "</svg>"


def svg_placares(nome_time, nome_adv, top):
    """Barras horizontais com os placares mais prováveis, coloridas pelo resultado."""
    linha_h, TOPO, ESQ, DIR = 30, 8, 64, 70
    H = TOPO + linha_h * len(top) + 8
    maximo = top[0][2]
    escala = (W - ESQ - DIR) / maximo
    partes = []
    for i, (gt, ga, p) in enumerate(top):
        y = TOPO + i * linha_h
        classe = "c-time" if gt > ga else "c-adv" if gt < ga else "c-empate"
        resultado = f"{nome_time} vence" if gt > ga else f"{nome_adv} vence" if gt < ga else "Empate"
        comprimento = p * escala
        partes.append(f'<g class="alvo" tabindex="0" role="img" aria-label="{html.escape(f"{gt} a {ga}: {pct(p)} ({resultado})")}" '
                      f'data-titulo="{nome_time} {gt} x {ga} {nome_adv}" data-linhas="{linhas_json([[resultado, pct(p), classe]])}">'
                      f'<rect class="hit" x="0" y="{y}" width="{W}" height="{linha_h}"/>'
                      f'<text class="rot-placar" x="{ESQ - 10}" y="{y + 19}" text-anchor="end">{gt} x {ga}</text>'
                      f'<path class="barra {classe}" d="M{ESQ},{y + 5} H{ESQ + comprimento - 4:.2f} Q{ESQ + comprimento:.2f},{y + 5} {ESQ + comprimento:.2f},{y + 9} '
                      f'V{y + 21} Q{ESQ + comprimento:.2f},{y + 25} {ESQ + comprimento - 4:.2f},{y + 25} H{ESQ} Z"/>'
                      f'<text class="valor" x="{ESQ + comprimento + 8:.2f}" y="{y + 19}">{pct(p)}</text></g>')
    return f'<svg viewBox="0 0 {W} {H}" role="group" aria-label="Placares mais prováveis">' + "".join(partes) + "</svg>"


def milhar(n):
    return f"{n:,}".replace(",", ".")


def ler_json(arq):
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}


def carregar_modelos(casa, fora, em_casa, rho):
    """Probabilidade de V/E/D do time no jogo, em cada modelo da última rodada (forcas_times_modelos.csv)."""
    meta = ler_json(ARQ_META_MODELOS)
    if not meta or not ARQ_FORCAS_MODELOS.exists():
        return []
    forcas_m = {}
    with open(ARQ_FORCAS_MODELOS, encoding="utf-8") as f:
        for l in csv.DictReader(f):
            forcas_m.setdefault(l["modelo"], {})[l["time"]] = (float(l["a"]), float(l["b"]), float(l["h"]))
    resultado = []
    for i, mdl in enumerate(meta["modelos"]):
        fm = forcas_m.get(mdl["id"], {})
        if casa not in fm or fora not in fm:
            continue
        a_c, b_c, h = fm[casa]
        a_f, b_f, _ = fm[fora]
        lam, mu = math.exp(h + a_c + b_f), math.exp(a_f + b_c)
        P = tabela_placares(lam, mu, rho)
        p_casa = sum(P[x][y] for x in range(MAX_GOLS + 1) for y in range(MAX_GOLS + 1) if x > y)
        p_emp = sum(P[x][x] for x in range(MAX_GOLS + 1))
        p_fora = 1 - p_casa - p_emp
        v, e, d = (p_casa, p_emp, p_fora) if em_casa else (p_fora, p_emp, p_casa)
        resultado.append({**mdl, "serie": SERIES[i % 4], "v": v, "e": e, "d": d})
    return resultado


def svg_modelos_jogo(nome_time, nome_adv, modelos):
    """Faixa entre os modelos: para vitória, empate e derrota, um ponto por modelo e a faixa do menor ao maior."""
    linha_h, TOP, BOT, E, DR = 50, 12, 36, 150, 60
    linhas = [(f"{nome_time} vence", "v"), ("Empate", "e"), (f"{nome_adv} vence", "d")]
    teto = 0.1
    while teto < max(m[k] for m in modelos for _, k in linhas) * 1.12:
        teto += 0.1
    x_de = lambda v: E + (W - E - DR) * v / teto
    Hh = TOP + linha_h * 3 + BOT
    base_y = TOP + linha_h * 3
    partes = []
    t = 0.0
    while t <= teto + 1e-9:
        partes.append(f'<line class="{"eixo" if t == 0 else "grade"}" x1="{x_de(t):.2f}" x2="{x_de(t):.2f}" y1="{TOP}" y2="{base_y}"/>')
        partes.append(f'<text class="tick" x="{x_de(t):.2f}" y="{base_y + 17}" text-anchor="middle">{int(round(t * 100))}%</text>')
        t += 0.1
    partes.append(f'<text class="tick" x="{(E + W - DR) / 2:.2f}" y="{base_y + 32}" text-anchor="middle">probabilidade</text>')
    for i, (rotulo, k) in enumerate(linhas):
        yc = TOP + i * linha_h + linha_h / 2
        vals = [m[k] for m in modelos]
        vmin, vmax = min(vals), max(vals)
        tip = [[m["nome"], pct(m[k]), m["serie"]] for m in modelos]
        partes.append(
            f'<g class="alvo" tabindex="0" role="img" aria-label="{html.escape(rotulo)}: de {pct(vmin)} a {pct(vmax)} entre os modelos" '
            f'data-titulo="{html.escape(rotulo)}" data-linhas="{linhas_json(tip)}">'
            f'<rect class="hit" x="0" y="{yc - linha_h / 2:.2f}" width="{W}" height="{linha_h}"/>'
            f'<text class="rot-modelo" x="4" y="{yc + 4:.2f}">{html.escape(rotulo)}</text>'
            f'<rect class="faixa" x="{x_de(vmin) - 8:.2f}" y="{yc - 11:.2f}" width="{x_de(vmax) - x_de(vmin) + 16:.2f}" height="22" rx="11"/>')
        for m in modelos:
            partes.append(f'<circle class="ponto {m["serie"]}" cx="{x_de(m[k]):.2f}" cy="{yc:.2f}" r="6"/>')
        partes.append(f'<text class="valor" x="{x_de(vmax) + 18:.2f}" y="{yc + 4:.2f}">'
                      f'{pct(vmin, 0) if abs(vmax - vmin) < 0.005 else pct(vmin, 0) + " a " + pct(vmax, 0)}</text></g>')
    return f'<svg viewBox="0 0 {W} {Hh}" role="group" aria-label="Probabilidades do jogo em cada modelo">' + "".join(partes) + "</svg>"


def ficha_jogo(modelos):
    meta, mm = ler_json(ARQ_META_PRINCIPAL), ler_json(ARQ_META_MODELOS)
    itens = [("Cálculo do jogo", "distribuição de placares calculada diretamente (Poisson + Dixon-Coles); este jogo não usa simulação")]
    if mm:
        itens.append(("Simulação do campeonato", f"{milhar(mm['n_simulacoes'])} simulações por modelo, "
                                                  f"{mm['jogos_restantes']} jogos simulados, semente {mm['semente']}"))
        itens.append(("Dados", f"até {mm['dados_ate']}: {mm['jogos_realizados']} jogos realizados (temporada {mm['temporada']})"))
        compl = mm.get("jogos_complementados") or []
        if compl:
            itens.append(("Resultados do ESPN", "o football-data ainda não tinha: " + "; ".join(
                f"{j['mandante']} {j['gols_mandante']} x {j['gols_visitante']} {j['visitante']} ({j['data']})" for j in compl)))
        itens.append(("ρ de Dixon-Coles", f"{mm['rho']:.3f}".replace(".", ",")))
        itens.append(("Gerado em", f"{dt.datetime.fromisoformat(mm['gerado_em']):%d/%m/%Y às %H:%M}"))
    linhas = "".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>" for k, v in itens)
    if modelos:
        linhas += ("<dt>Modelos comparados</dt><dd><ul class=\"modelos\">" + "".join(
            f'<li><i class="{m["serie"]}"></i><span><b>{html.escape(m["nome"])}</b>: {html.escape(m["descricao"])}</span></li>'
            for m in modelos) + "</ul></dd>")
    return f'<dl class="ficha">{linhas}</dl>'


MODELO = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITULO__</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb;
  --ink: #0b0b0b; --ink-2: #52514e; --ink-3: #898781;
  --grade: #e1e0d9; --eixo: #c3c2b7; --borda: rgba(11,11,11,0.10);
  --c-time: #2a78d6; --c-adv: #eb6834; --c-empate: #c9c8c0; --hover: rgba(11,11,11,0.05);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --faixa: rgba(11,11,11,0.06);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19;
    --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #898781;
    --grade: #2c2c2a; --eixo: #383835; --borda: rgba(255,255,255,0.10);
    --c-time: #3987e5; --c-adv: #d95926; --c-empate: #55544f; --hover: rgba(255,255,255,0.06);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --faixa: rgba(255,255,255,0.07);
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19;
  --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #898781;
  --grade: #2c2c2a; --eixo: #383835; --borda: rgba(255,255,255,0.10);
  --c-time: #3987e5; --c-adv: #d95926; --c-empate: #55544f; --hover: rgba(255,255,255,0.06);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --faixa: rgba(255,255,255,0.07);
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px; background: var(--page); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.cartao { position: relative; max-width: 760px; margin: 0 auto; background: var(--surface);
  border: 1px solid var(--borda); border-radius: 12px; padding: 20px 20px 16px; }
h1 { font-size: 18px; font-weight: 600; margin: 0 0 2px; }
h2 { font-size: 14px; font-weight: 600; margin: 22px 0 2px; }
.sub { color: var(--ink-2); font-size: 14px; margin: 0 0 14px; }
.nota-secao { color: var(--ink-2); font-size: 13px; margin: 0 0 8px; }
.heroi { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
.heroi .numero { font-size: 56px; font-weight: 600; line-height: 1; }
.heroi .legenda { color: var(--ink-2); font-size: 14px; max-width: 400px; }
.heroi .legenda b { color: var(--ink); font-weight: 600; }
.resultado { display: flex; gap: 2px; height: 14px; }
.resultado div:first-child { border-radius: 7px 0 0 7px; } .resultado div:last-child { border-radius: 0 7px 7px 0; }
.chaves { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; font-size: 13px; color: var(--ink-2); }
.chaves .item { display: flex; flex-direction: column; gap: 2px; }
.chaves .valor-grande { font-size: 20px; font-weight: 600; color: var(--ink); }
.chaves i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }
.c-time { background: var(--c-time); } .c-adv { background: var(--c-adv); } .c-empate { background: var(--c-empate); }
svg { width: 100%; min-width: 560px; height: auto; display: block; }
.rolagem { overflow-x: auto; }
svg text { font-family: inherit; }
svg .c-time { fill: var(--c-time); background: none; } svg .c-adv { fill: var(--c-adv); background: none; }
svg .c-empate { fill: var(--c-empate); background: none; }
.grade { stroke: var(--grade); stroke-width: 1; } .eixo { stroke: var(--eixo); stroke-width: 1; }
.tick { fill: var(--ink-3); font-size: 12px; }
.valor { fill: var(--ink); font-size: 12px; font-weight: 600; }
.rot-placar { fill: var(--ink-2); font-size: 13px; font-weight: 600; }
.hit { fill: transparent; }
.alvo { outline: none; }
.alvo:hover .hit, .alvo:focus-visible .hit { fill: var(--hover); }
.alvo:focus-visible .hit { stroke: var(--ink); stroke-width: 1.5; }
.alvo:hover .barra, .alvo:focus-visible .barra { filter: brightness(1.12); }
.legenda-chaves { display: flex; gap: 18px; flex-wrap: wrap; font-size: 13px; color: var(--ink-2); margin: 6px 0 0; }
.chave { display: inline-flex; align-items: center; gap: 6px; }
.chave i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
#tip { position: absolute; pointer-events: none; opacity: 0; transition: opacity .08s; z-index: 5;
  background: var(--surface); border: 1px solid var(--borda); border-radius: 8px; padding: 8px 10px;
  box-shadow: 0 4px 14px rgba(0,0,0,.12); font-size: 13px; white-space: nowrap; }
#tip .t { color: var(--ink-2); margin-bottom: 4px; }
#tip .l { display: flex; align-items: center; gap: 8px; }
#tip .l i { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
#tip .l b { font-size: 15px; font-weight: 600; margin-left: auto; padding-left: 12px; }
button { font: inherit; font-size: 13px; color: var(--ink-2); background: none; border: 1px solid var(--borda);
  border-radius: 8px; padding: 6px 10px; cursor: pointer; margin-top: 14px; }
button:hover { background: var(--hover); }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 10px; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grade); }
th { color: var(--ink-2); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.nota { color: var(--ink-3); font-size: 12px; margin: 14px 0 0; }
.rot-modelo { fill: var(--ink-2); font-size: 13px; font-weight: 600; }
.faixa { fill: var(--faixa); }
.ponto { stroke: var(--surface); stroke-width: 2; }
.s1 { fill: var(--s1); background: var(--s1); } .s2 { fill: var(--s2); background: var(--s2); }
.s3 { fill: var(--s3); background: var(--s3); } .s4 { fill: var(--s4); background: var(--s4); }
.ficha { display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; font-size: 13px; margin: 8px 0 0;
  padding: 12px 14px; background: var(--hover); border-radius: 8px; }
.ficha dt { color: var(--ink-2); font-weight: 600; } .ficha dd { margin: 0; color: var(--ink); }
.ficha ul { margin: 0; padding: 0; list-style: none; display: grid; gap: 4px; }
.ficha li { display: flex; gap: 8px; align-items: baseline; }
.ficha li i { width: 10px; height: 10px; border-radius: 2px; flex: none; }
.ficha li span { color: var(--ink-2); } .ficha li b { color: var(--ink); font-weight: 600; }
@media (max-width: 560px) { .ficha { grid-template-columns: 1fr; } }
[hidden] { display: none; }
</style>
</head>
<body>
<main class="cartao">
  <h1>__TITULO__</h1>
  <p class="sub">__SUBTITULO__</p>
  <div class="heroi"><div class="numero">__HEROI__</div><div class="legenda">__HEROI_LEGENDA__</div></div>
  <div class="resultado" role="img" aria-label="__ARIA_RESULTADO__">__SEGMENTOS__</div>
  <div class="chaves">__CHAVES__</div>

  <h2>Quantos gols cada time faz</h2>
  <p class="nota-secao">Probabilidade de cada time marcar 0, 1, 2… gols no jogo.</p>
  <div class="rolagem">__SVG_HISTOGRAMA__</div>
  <div class="legenda-chaves">
    <span class="chave"><i class="c-time"></i>__NOME_TIME__</span>
    <span class="chave"><i class="c-adv"></i>__NOME_ADV__</span>
  </div>

  <h2>Placares mais prováveis</h2>
  <p class="nota-secao">Os __N_PLACARES__ placares mais prováveis (gols de __NOME_TIME__ x gols de __NOME_ADV__); a cor mostra o resultado.</p>
  <div class="rolagem">__SVG_PLACARES__</div>

  __SECAO_MODELOS__

  <h2>Ficha da simulação</h2>
  __FICHA__

  <button id="alternar" type="button" aria-expanded="false" aria-controls="tabelas">Ver como tabela</button>
  <div id="tabelas" hidden>__TABELAS__</div>
  <p class="nota">__NOTA__</p>
  <div id="tip" role="status"></div>
</main>
<script>
const cartao = document.querySelector('.cartao');
const tip = document.getElementById('tip');

function mostrar(g, x, y) {
  tip.replaceChildren();
  const t = document.createElement('div'); t.className = 't'; t.textContent = g.dataset.titulo; tip.append(t);
  for (const [nome, valor, cor] of JSON.parse(g.dataset.linhas)) {
    const l = document.createElement('div'); l.className = 'l';
    const chave = document.createElement('i'); chave.className = cor;
    const n = document.createElement('span'); n.textContent = nome;
    const v = document.createElement('b'); v.textContent = valor;
    l.append(chave, n, v); tip.append(l);
  }
  const r = cartao.getBoundingClientRect();
  const esq = Math.min(Math.max(x - r.left + 14, 0), r.width - tip.offsetWidth);
  tip.style.left = esq + 'px';
  tip.style.top = Math.max(y - r.top - tip.offsetHeight - 10, 0) + 'px';
  tip.style.opacity = 1;
}
function esconder() { tip.style.opacity = 0; }

document.querySelectorAll('.alvo').forEach(g => {
  g.addEventListener('pointermove', e => mostrar(g, e.clientX, e.clientY));
  g.addEventListener('pointerleave', esconder);
  g.addEventListener('focus', () => { const b = g.getBoundingClientRect(); mostrar(g, b.left + b.width / 2, b.top + 30); });
  g.addEventListener('blur', esconder);
});

const botao = document.getElementById('alternar'), tabelas = document.getElementById('tabelas');
botao.addEventListener('click', () => {
  tabelas.hidden = !tabelas.hidden;
  botao.setAttribute('aria-expanded', String(!tabelas.hidden));
  botao.textContent = tabelas.hidden ? 'Ver como tabela' : 'Esconder tabela';
});
</script>
</body>
</html>
"""


def main():
    time = sys.argv[1] if len(sys.argv) > 1 else "Corinthians"
    forcas, media_casa, media_fora, rho = carregar_modelo()

    if len(sys.argv) >= 4:   # adversário e mando informados à mão
        mando = sys.argv[-1].lower()
        adversario = " ".join(sys.argv[2:-1])
        casa, fora = (time, adversario) if mando == "casa" else (adversario, time)
        data = None
    else:
        casa, fora, data = proximo_jogo(time)
    for t in (casa, fora):
        if t not in forcas:
            raise SystemExit(f"Time '{t}' não encontrado em {ARQ_FORCAS}")

    em_casa = casa == time
    adversario = fora if em_casa else casa
    lam = forcas[casa][0] * forcas[fora][1] * media_casa     # gols esperados do mandante (antes da correção)
    mu = forcas[fora][0] * forcas[casa][1] * media_fora
    P = tabela_placares(lam, mu, rho)

    # do ponto de vista do time (gt = gols do time, ga = gols do adversário)
    g = lambda x, y: (x, y) if em_casa else (y, x)
    celulas = [(*g(x, y), P[x][y]) for x in range(MAX_GOLS + 1) for y in range(MAX_GOLS + 1)]
    pt = [sum(p for gt, ga, p in celulas if gt == k) for k in range(MAX_GOLS + 1)]
    pa = [sum(p for gt, ga, p in celulas if ga == k) for k in range(MAX_GOLS + 1)]
    p_vit = sum(p for gt, ga, p in celulas if gt > ga)
    p_emp = sum(p for gt, ga, p in celulas if gt == ga)
    p_der = sum(p for gt, ga, p in celulas if gt < ga)
    top = sorted(celulas, key=lambda c: -c[2])[:N_PLACARES]
    esp_t, esp_a = sum(k * p for k, p in enumerate(pt)), sum(k * p for k, p in enumerate(pa))
    modelos = carregar_modelos(casa, fora, em_casa, rho)   # V/E/D do jogo em cada modelo da rodada

    nome_t, nome_a = html.escape(time), html.escape(adversario)
    quando = ""
    if data:
        local = data - dt.timedelta(hours=3)   # UTC -> Brasília
        quando = f"{local:%d/%m} às {local:%H:%M} (Brasília) · "
    subtitulo = f"{quando}{nome_t} joga {'em casa' if em_casa else 'fora'}"

    segmentos = "".join(f'<div class="{c}" style="flex: {max(p, 0.001):.4f}"></div>'
                        for c, p in (("c-time", p_vit), ("c-empate", p_emp), ("c-adv", p_der)))
    chaves = "".join(f'<div class="item"><span><i class="{c}"></i>{rot}</span><span class="valor-grande">{pct(p)}</span></div>'
                     for c, rot, p in (("c-time", f"{nome_t} vence", p_vit), ("c-empate", "Empate", p_emp),
                                       ("c-adv", f"{nome_a} vence", p_der)))
    gt0, ga0, p0 = top[0]

    tab_gols = ('<table><thead><tr><th>Gols</th><th class="num">' + nome_t + '</th><th class="num">' + nome_a + '</th></tr></thead><tbody>'
                + "".join(f'<tr><td>{k}{"+" if k == GOLS_MOSTRADOS else ""}</td>'
                          f'<td class="num">{pct(pt[k] if k < GOLS_MOSTRADOS else sum(pt[GOLS_MOSTRADOS:]))}</td>'
                          f'<td class="num">{pct(pa[k] if k < GOLS_MOSTRADOS else sum(pa[GOLS_MOSTRADOS:]))}</td></tr>'
                          for k in range(GOLS_MOSTRADOS + 1)) + '</tbody></table>')
    resultado = lambda gt, ga: f"Vitória de {nome_t}" if gt > ga else f"Vitória de {nome_a}" if gt < ga else "Empate"
    tab_placares = ('<table><thead><tr><th>Placar (' + nome_t + ' x ' + nome_a + ')</th><th>Resultado</th><th class="num">Probabilidade</th></tr></thead><tbody>'
                    + "".join(f'<tr><td>{gt} x {ga}</td><td>{resultado(gt, ga)}</td><td class="num">{pct(p)}</td></tr>'
                              for gt, ga, p in top) + '</tbody></table>')
    decimal = lambda v: f"{v:.1f}".replace(".", ",")

    conteudo = {
        "__TITULO__": f"{nome_t} x {nome_a}" if em_casa else f"{nome_a} x {nome_t}",
        "__SUBTITULO__": subtitulo,
        "__HEROI__": pct(p_vit),
        "__HEROI_LEGENDA__": f"de chance de <b>{nome_t}</b> vencer. Placar mais provável: <b>{gt0} x {ga0}</b> ({pct(p0)}). "
                             f"Gols esperados: {nome_t} {decimal(esp_t)}, {nome_a} {decimal(esp_a)}."
                             + (f"<br>Chance de vitória entre os {len(modelos)} modelos: "
                                f"<b>{pct(min(m['v'] for m in modelos))} a {pct(max(m['v'] for m in modelos))}</b>."
                                if modelos else ""),
        "__SECAO_MODELOS__": ("<h2>O que cada modelo diz</h2><p class=\"nota-secao\">Os modelos usam informação diferente "
                              "(gols dos jogos ou odds de fechamento); a faixa vai do menor ao maior valor.</p>"
                              f"<div class=\"rolagem\">{svg_modelos_jogo(nome_t, nome_a, modelos)}</div>"
                              "<div class=\"legenda-chaves\">" + "".join(
                                  f'<span class="chave"><i class="{m["serie"]}"></i>{html.escape(m["nome"])}</span>'
                                  for m in modelos) + "</div>") if modelos else "",
        "__FICHA__": ficha_jogo(modelos),
        "__ARIA_RESULTADO__": html.escape(f"{nome_t} vence {pct(p_vit)}, empate {pct(p_emp)}, {nome_a} vence {pct(p_der)}"),
        "__SEGMENTOS__": segmentos,
        "__CHAVES__": chaves,
        "__SVG_HISTOGRAMA__": svg_histograma(nome_t, nome_a, pt, pa),
        "__SVG_PLACARES__": svg_placares(nome_t, nome_a, top),
        "__NOME_TIME__": nome_t, "__NOME_ADV__": nome_a, "__N_PLACARES__": str(N_PLACARES),
        "__TABELAS__": tab_gols + tab_placares,
        "__NOTA__": "Modelo: Poisson com correção de Dixon-Coles; força dos times calculada com a temporada atual e as "
                    "3 anteriores (peso decrescente). Estimativa probabilística, não uma previsão; as probabilidades "
                    "carregam a incerteza de a força dos times ser estimada com poucos jogos.",
    }
    saida = MODELO
    for chave, valor in conteudo.items():
        saida = saida.replace(chave, valor)
    PASTA_SAIDA.mkdir(exist_ok=True)
    arquivo = PASTA_SAIDA / f"jogo_{time.lower().replace(' ', '_')}.html"
    arquivo.write_text(saida, encoding="utf-8")
    print(f"{time} x {adversario}: vitória {pct(p_vit)}, empate {pct(p_emp)}, derrota {pct(p_der)}; "
          f"placar mais provável {gt0} x {ga0} ({pct(p0)})")
    print(f"Gráfico salvo em {arquivo}")


if __name__ == "__main__":
    main()
