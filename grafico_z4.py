"""
Gráfico da posição final de um time nas simulações, com o Z4 em destaque, a faixa entre os modelos
e a ficha da simulação (quantas simulações, semente, dados até quando, bootstrap, modelos) na tela.

Tudo é lido dos arquivos da última rodada (python gerar_tudo.py cria todos):
  dados/distribuicao_posicoes.csv           distribuição do modelo principal (barras) e nº de simulações
  dados/distribuicao_posicoes_modelos.csv   distribuição de cada modelo (faixa entre modelos)
  dados/distribuicao_posicoes_ic.csv, dados/intervalos_z4_titulo.csv   intervalos de 95% (bootstrap)
  dados/metadados_*.json                    ficha da rodada
Os arquivos opcionais que não existirem são simplesmente omitidos do gráfico.
Escreve um HTML autocontido em graficos/z4_<time>.html. Só usa a biblioteca padrão do Python.

Como rodar:
    python grafico_z4.py                # Corinthians
    python grafico_z4.py Gremio         # outro time (nome como aparece em dados/dados_2026.csv)
"""

import csv
import datetime as dt
import html
import json
import math
import sys
from pathlib import Path

PASTA = Path(__file__).resolve().parent
D = PASTA / "dados"
ARQ_DISTRIBUICAO = D / "distribuicao_posicoes.csv"
ARQ_MODELOS = D / "distribuicao_posicoes_modelos.csv"
ARQ_POSICOES_IC = D / "distribuicao_posicoes_ic.csv"
ARQ_RESUMO_IC = D / "intervalos_z4_titulo.csv"
PASTA_SAIDA = PASTA / "graficos"
ZONA_Z4 = 4  # os 4 últimos colocados
SERIES = ["s1", "s2", "s3", "s4"]  # cores dos modelos, em ordem fixa (a 1ª é a do modelo principal)

# dimensões dos SVGs (unidades do viewBox)
W, H = 680, 340
ESQ, DIR, TOPO, BASE = 46, 12, 22, 64
LARG_PLOT, ALT_PLOT = W - ESQ - DIR, H - TOPO - BASE
LARG_BARRA = 20  # barras finas (máx. 24 px), com ar entre elas


def pct(v, casas=1):
    """0,263 -> '26,3%' (formato brasileiro)."""
    if v * 100 < 0.05:
        return "<0,1%"
    return f"{v * 100:.{casas}f}".replace(".", ",") + "%"


def milhar(n):
    return f"{n:,}".replace(",", ".")


def ler_json(arq):
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}


def carregar(time):
    """Lê tudo o que o gráfico usa. O que for opcional e não existir vem vazio."""
    with open(ARQ_DISTRIBUICAO, encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            if linha["time"] == time:
                n = int(float(linha["n_simulacoes"]))
                probs = [float(linha[str(p)]) for p in range(1, 21) if str(p) in linha]
                break
        else:
            raise SystemExit(f"Time '{time}' não encontrado em {ARQ_DISTRIBUICAO}")

    dados = {"n": n, "probs": probs, "ic": None, "ic_z4": None, "modelos": [],
             "meta": ler_json(D / "metadados_modelo_principal.json"),
             "meta_modelos": ler_json(D / "metadados_modelos.json"),
             "meta_boot": ler_json(D / "metadados_bootstrap.json")}

    if ARQ_POSICOES_IC.exists():
        with open(ARQ_POSICOES_IC, encoding="utf-8") as f:
            linhas = sorted((l for l in csv.DictReader(f) if l["time"] == time), key=lambda l: int(l["posicao"]))
        if linhas:
            dados["ic"] = [(float(l["ic_inf"]), float(l["ic_sup"])) for l in linhas]
    if ARQ_RESUMO_IC.exists():
        with open(ARQ_RESUMO_IC, encoding="utf-8") as f:
            for l in csv.DictReader(f):
                if l["time"] == time:
                    dados["ic_z4"] = (float(l["z4_inf"]), float(l["z4_sup"]))

    if ARQ_MODELOS.exists() and dados["meta_modelos"]:
        por_modelo = {}
        with open(ARQ_MODELOS, encoding="utf-8") as f:
            for l in csv.DictReader(f):
                if l["time"] == time:
                    por_modelo.setdefault(l["modelo"], {})[int(l["posicao"])] = float(l["prob"])
        for i, mdl in enumerate(dados["meta_modelos"]["modelos"]):
            if mdl["id"] in por_modelo:
                pm = por_modelo[mdl["id"]]
                p = [pm[k] for k in sorted(pm)]
                dados["modelos"].append({**mdl, "probs": p, "z4": sum(p[-ZONA_Z4:]), "serie": SERIES[i % 4]})
    return dados


def teto_do_eixo(maximo, passo=0.05):
    teto = passo
    while teto < maximo * 1.15:
        teto += passo
    return teto, passo


def barra_arredondada(x, y, w, h, r=4):
    """Barra com o topo arredondado (4px) e a base reta, apoiada na linha de base."""
    r = min(r, h, w / 2)
    return (f"M{x:.2f},{y + h:.2f} V{y + r:.2f} Q{x:.2f},{y:.2f} {x + r:.2f},{y:.2f} "
            f"H{x + w - r:.2f} Q{x + w:.2f},{y:.2f} {x + w:.2f},{y + r:.2f} V{y + h:.2f} Z")


def linhas_json(linhas):
    return html.escape(json.dumps(linhas, ensure_ascii=False), quote=True)


# ----------------------------------------------------------------------
# PAINEL 1: DISTRIBUIÇÃO DA POSIÇÃO FINAL (modelo principal, com intervalo de 95%)
# ----------------------------------------------------------------------
def svg_posicoes(d):
    probs, ic, modelos = d["probs"], d["ic"], d["modelos"]
    T = len(probs)
    slot = LARG_PLOT / T
    topo_dados = max([s for _, s in ic] + probs) if ic else max(probs)
    teto, passo = teto_do_eixo(topo_dados)
    y_de = lambda v: TOPO + ALT_PLOT * (1 - v / teto)
    base_y = TOPO + ALT_PLOT
    partes = []

    v = 0.0
    while v <= teto + 1e-9:
        y = y_de(v)
        partes.append(f'<line class="{"eixo" if v == 0 else "grade"}" x1="{ESQ}" x2="{W - DIR}" y1="{y:.2f}" y2="{y:.2f}"/>')
        partes.append(f'<text class="tick" x="{ESQ - 8}" y="{y + 4:.2f}" text-anchor="end">{int(round(v * 100))}%</text>')
        v += passo

    for i, p in enumerate(probs):
        pos = i + 1
        em_z4 = pos > T - ZONA_Z4
        x_slot = ESQ + i * slot
        cx = x_slot + slot / 2
        lo, hi = ic[i] if ic else (p, p)
        titulo = f"{pos}º lugar" + (" (Z4)" if em_z4 else "")
        linhas = []
        if modelos:   # um valor por modelo, na cor de cada um
            linhas = [[m["nome"], pct(m["probs"][i]), m["serie"]] for m in modelos]
        else:
            linhas = [["Modelo principal", pct(p), "s1"]]
        if ic:
            linhas.append(["Intervalo 95% (bootstrap, modelo principal)", f"{pct(lo)} a {pct(hi)}", ""])
        resumo = f"{titulo}: {pct(p)} das simulações" + (f"; intervalo de 95%: {pct(lo)} a {pct(hi)}" if ic else "")
        partes.append(
            f'<g class="alvo" tabindex="0" role="img" aria-label="{html.escape(resumo)}" '
            f'data-titulo="{html.escape(titulo)}" data-linhas="{linhas_json(linhas)}">'
            f'<rect class="hit" x="{x_slot:.2f}" y="{TOPO}" width="{slot:.2f}" height="{ALT_PLOT}"/>')
        alt = base_y - y_de(p)
        if alt >= 0.5:
            partes.append(f'<path class="barra {"z4" if em_z4 else "resto"}" '
                          f'd="{barra_arredondada(cx - LARG_BARRA / 2, y_de(p), LARG_BARRA, alt)}"/>')
        topo_marca = y_de(p)
        if ic and hi >= 0.0005:
            y_hi, y_lo = y_de(hi), y_de(lo)
            partes.append(f'<path class="ic" d="M{cx:.2f},{y_hi:.2f} V{y_lo:.2f} '
                          f'M{cx - 4:.2f},{y_hi:.2f} H{cx + 4:.2f} M{cx - 4:.2f},{y_lo:.2f} H{cx + 4:.2f}"/>')
            topo_marca = y_hi
        if em_z4 and p * 100 >= 0.05:
            partes.append(f'<text class="valor" x="{cx:.2f}" y="{topo_marca - 6:.2f}" text-anchor="middle">{pct(p)}</text>')
        partes.append(f'<text class="tick" x="{cx:.2f}" y="{base_y + 17:.2f}" text-anchor="middle">{pos}º</text></g>')

    x0 = ESQ + (T - ZONA_Z4) * slot + 4
    x1 = ESQ + T * slot - 4
    yb = base_y + 30
    partes.append(f'<path class="colchete" d="M{x0:.2f},{yb - 5} V{yb} H{x1:.2f} V{yb - 5}"/>')
    partes.append(f'<text class="rotulo-z4" x="{(x0 + x1) / 2:.2f}" y="{yb + 16}" text-anchor="middle">Z4 (rebaixamento)</text>')
    partes.append(f'<text class="tick" x="{ESQ + (T - ZONA_Z4) * slot / 2:.2f}" y="{yb + 16}" '
                  f'text-anchor="middle">posição final no campeonato</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="group" aria-label="Probabilidade de cada posição final">' + "".join(partes) + "</svg>"


# ----------------------------------------------------------------------
# PAINEL 2: CHANCE DE Z4 SEGUNDO CADA MODELO (a faixa entre os modelos)
# ----------------------------------------------------------------------
def svg_modelos(d):
    modelos, ic_z4, n = d["modelos"], d["ic_z4"], d["n"]
    linha_h, TOP, BOT, E, DR = 42, 30, 34, 210, 70
    Hh = TOP + linha_h * len(modelos) + BOT
    valores = [m["z4"] for m in modelos] + ([ic_z4[1]] if ic_z4 else [])
    teto = 0.1
    while teto < max(valores) * 1.1:
        teto += 0.1
    x_de = lambda v: E + (W - E - DR) * v / teto
    base_y = TOP + linha_h * len(modelos)
    partes = []

    # faixa entre os modelos (do menor ao maior valor de Z4)
    vmin, vmax = min(m["z4"] for m in modelos), max(m["z4"] for m in modelos)
    partes.append(f'<rect class="faixa" x="{x_de(vmin):.2f}" y="{TOP - 6}" width="{max(x_de(vmax) - x_de(vmin), 1):.2f}" '
                  f'height="{base_y - TOP + 6}"/>')
    partes.append(f'<text class="rotulo-faixa" x="{(x_de(vmin) + x_de(vmax)) / 2:.2f}" y="{TOP - 12}" text-anchor="middle">'
                  f'faixa entre os modelos: {pct(vmin, 0)} a {pct(vmax, 0)}</text>')

    t = 0.0
    while t <= teto + 1e-9:
        partes.append(f'<line class="{"eixo" if t == 0 else "grade"}" x1="{x_de(t):.2f}" x2="{x_de(t):.2f}" y1="{TOP - 6}" y2="{base_y}"/>')
        partes.append(f'<text class="tick" x="{x_de(t):.2f}" y="{base_y + 17}" text-anchor="middle">{int(round(t * 100))}%</text>')
        t += 0.1 if teto <= 0.8 else 0.2
    partes.append(f'<text class="tick" x="{(E + W - DR) / 2:.2f}" y="{base_y + 32}" text-anchor="middle">chance de terminar no Z4</text>')

    for i, mdl in enumerate(modelos):
        yc = TOP + i * linha_h + linha_h / 2
        linhas = [["Chance de Z4", pct(mdl["z4"]), mdl["serie"]]]
        rotulo_x = x_de(mdl["z4"]) + 14
        if i == 0 and ic_z4:
            linhas.append(["Intervalo 95% (bootstrap)", f"{pct(ic_z4[0])} a {pct(ic_z4[1])}", ""])
            linhas.append([f"Erro de simulação (95%, N = {milhar(n)})",
                           f"±{1.96 * math.sqrt(mdl['z4'] * (1 - mdl['z4']) / n) * 100:.2f} pp".replace(".", ","), ""])
            rotulo_x = x_de(ic_z4[1]) + 12
        partes.append(
            f'<g class="alvo" tabindex="0" role="img" aria-label="{html.escape(mdl["nome"])}: {pct(mdl["z4"])} de chance de Z4" '
            f'data-titulo="{html.escape(mdl["nome"])}" data-linhas="{linhas_json(linhas)}">'
            f'<rect class="hit" x="0" y="{yc - linha_h / 2:.2f}" width="{W}" height="{linha_h}"/>'
            f'<rect class="{mdl["serie"]} chave-svg" x="4" y="{yc - 5:.2f}" width="10" height="10" rx="2"/>'
            f'<text class="rot-modelo" x="22" y="{yc + 4:.2f}">{html.escape(mdl["nome"])}</text>')
        if i == 0 and ic_z4:
            partes.append(f'<rect class="intervalo {mdl["serie"]}" x="{x_de(ic_z4[0]):.2f}" y="{yc - 4:.2f}" '
                          f'width="{x_de(ic_z4[1]) - x_de(ic_z4[0]):.2f}" height="8" rx="4"/>')
        partes.append(f'<circle class="ponto {mdl["serie"]}" cx="{x_de(mdl["z4"]):.2f}" cy="{yc:.2f}" r="6"/>')
        partes.append(f'<text class="valor" x="{rotulo_x:.2f}" y="{yc + 4:.2f}">{pct(mdl["z4"])}</text></g>')

    return f'<svg viewBox="0 0 {W} {Hh}" role="group" aria-label="Chance de Z4 segundo cada modelo">' + "".join(partes) + "</svg>"


# ----------------------------------------------------------------------
# FICHA DA SIMULAÇÃO (aparece na tela)
# ----------------------------------------------------------------------
def ficha(d, p_z4):
    n, meta, mm, mb = d["n"], d["meta"], d["meta_modelos"], d["meta_boot"]
    itens = []

    sims = f"{milhar(n)} (modelo principal)"
    if mm and mm.get("n_simulacoes"):
        if mm["n_simulacoes"] == n:
            sims = f"{milhar(n)} por modelo ({len(mm['modelos'])} modelos)"
        else:
            sims = (f"{milhar(n)} no modelo principal e {milhar(mm['n_simulacoes'])} nos demais "
                    f"<b>(rodadas com tamanhos diferentes: rode gerar_tudo.py)</b>")
    itens.append(("Simulações", sims))
    erro = 1.96 * math.sqrt(p_z4 * (1 - p_z4) / n) * 100
    itens.append(("Erro de simulação (Monte Carlo, 95%)", f"±{erro:.2f} ponto percentual neste Z4; diminui com mais simulações".replace(".", ",", 1)))
    if mb:
        itens.append(("Incerteza dos parâmetros (bootstrap)",
                      f"{mb['versoes']} versões da força dos times, {milhar(mb['simulacoes_por_versao'])} simulações cada; "
                      f"intervalo de {mb['nivel']:.0%} (percentis 2,5 e 97,5)"))
    if meta:
        itens.append(("Dados", f"até {meta['dados_ate']}: {meta['jogos_realizados']} jogos realizados, "
                               f"{meta['jogos_restantes']} por simular (temporada {meta['temporada']})"))
        compl = meta.get("jogos_complementados") or []
        if compl:
            itens.append(("Resultados do ESPN", "o football-data ainda não tinha: " + "; ".join(
                f"{j['mandante']} {j['gols_mandante']} x {j['gols_visitante']} {j['visitante']} ({j['data']})" for j in compl)))
        itens.append(("Semente · lotes", f"{meta['semente']} · lotes de {milhar(meta['tamanho_lote'])} simulações"))
        itens.append(("ρ de Dixon-Coles", f"{meta['rho']:.3f}".replace(".", ",")))
        gerado = dt.datetime.fromisoformat(meta["gerado_em"])
        itens.append(("Gerado em", f"{gerado:%d/%m/%Y às %H:%M}"))
    linhas = "".join(f"<dt>{html.escape(k)}</dt><dd>{v if '<b>' in v else html.escape(v)}</dd>" for k, v in itens)

    lista_modelos = ""
    if d["modelos"]:
        lista_modelos = ("<dt>Modelos comparados</dt><dd><ul class=\"modelos\">" + "".join(
            f'<li><i class="{m["serie"]}"></i><span><b>{html.escape(m["nome"])}</b>: {html.escape(m["descricao"])}</span></li>'
            for m in d["modelos"]) + "</ul></dd>")
    return f'<dl class="ficha">{linhas}{lista_modelos}</dl>'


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
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100;
  --acento: var(--s1); --resto: #c9c8c0; --hover: rgba(11,11,11,0.05); --faixa: rgba(11,11,11,0.06);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19;
    --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #898781;
    --grade: #2c2c2a; --eixo: #383835; --borda: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
    --resto: #55544f; --hover: rgba(255,255,255,0.06); --faixa: rgba(255,255,255,0.07);
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19;
  --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #898781;
  --grade: #2c2c2a; --eixo: #383835; --borda: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
  --resto: #55544f; --hover: rgba(255,255,255,0.06); --faixa: rgba(255,255,255,0.07);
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
.heroi { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }
.heroi .numero { font-size: 56px; font-weight: 600; line-height: 1; }
.heroi .legenda { color: var(--ink-2); font-size: 14px; max-width: 420px; }
.heroi .legenda b { color: var(--ink); font-weight: 600; }
.rolagem { overflow-x: auto; }  /* em telas estreitas o gráfico rola dentro do cartão, sem encolher o texto */
svg { width: 100%; min-width: 560px; height: auto; display: block; }
svg text { font-family: inherit; }
.grade { stroke: var(--grade); stroke-width: 1; }
.eixo { stroke: var(--eixo); stroke-width: 1; }
.tick { fill: var(--ink-3); font-size: 12px; }
.valor { fill: var(--ink); font-size: 12px; font-weight: 600; }
.rotulo-z4, .rot-modelo { fill: var(--ink-2); font-size: 12px; font-weight: 600; }
.rot-modelo { font-size: 13px; }
.rotulo-faixa { fill: var(--ink-2); font-size: 12px; }
.colchete { fill: none; stroke: var(--ink-3); stroke-width: 1; }
.barra.z4 { fill: var(--acento); } .barra.resto { fill: var(--resto); }
.ic { fill: none; stroke: var(--ink); stroke-width: 1.25; }
.faixa { fill: var(--faixa); }
.s1 { fill: var(--s1); background: var(--s1); } .s2 { fill: var(--s2); background: var(--s2); }
.s3 { fill: var(--s3); background: var(--s3); } .s4 { fill: var(--s4); background: var(--s4); }
.intervalo { opacity: .28; }
.ponto { stroke: var(--surface); stroke-width: 2; }
.hit { fill: transparent; }
.alvo { outline: none; }
.alvo:hover .hit, .alvo:focus-visible .hit { fill: var(--hover); }
.alvo:focus-visible .hit { stroke: var(--ink); stroke-width: 1.5; }
.alvo:hover .barra, .alvo:focus-visible .barra, .alvo:hover .ponto { filter: brightness(1.12); }
.legenda-chaves { display: flex; gap: 18px; flex-wrap: wrap; font-size: 13px; color: var(--ink-2); margin: 6px 0 4px; }
.chave { display: inline-flex; align-items: center; gap: 6px; }
.chave i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.chave .z4 { background: var(--acento); } .chave .resto { background: var(--resto); }
.chave svg { width: 10px; height: 14px; min-width: 0; }
.ficha { display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; font-size: 13px; margin: 8px 0 0;
  padding: 12px 14px; background: var(--hover); border-radius: 8px; }
.ficha dt { color: var(--ink-2); font-weight: 600; } .ficha dd { margin: 0; color: var(--ink); }
.ficha ul { margin: 0; padding: 0; list-style: none; display: grid; gap: 4px; }
.ficha li { display: flex; gap: 8px; align-items: baseline; }
.ficha li i { width: 10px; height: 10px; border-radius: 2px; flex: none; }
.ficha li span { color: var(--ink-2); } .ficha li b { color: var(--ink); font-weight: 600; }
#tip { position: absolute; pointer-events: none; opacity: 0; transition: opacity .08s; z-index: 5;
  background: var(--surface); border: 1px solid var(--borda); border-radius: 8px; padding: 8px 10px;
  box-shadow: 0 4px 14px rgba(0,0,0,.12); font-size: 13px; white-space: nowrap; }
#tip .t { color: var(--ink-2); margin-bottom: 4px; }
#tip .l { display: flex; align-items: center; gap: 8px; }
#tip .l i { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
#tip .l b { font-size: 15px; font-weight: 600; margin-left: auto; padding-left: 12px; }
button { font: inherit; font-size: 13px; color: var(--ink-2); background: none; border: 1px solid var(--borda);
  border-radius: 8px; padding: 6px 10px; cursor: pointer; margin-top: 12px; }
button:hover { background: var(--hover); }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 10px; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grade); }
th { color: var(--ink-2); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.nota { color: var(--ink-3); font-size: 12px; margin: 14px 0 0; }
[hidden] { display: none; }
@media (max-width: 560px) { .ficha { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main class="cartao">
  <h1>__TITULO__</h1>
  <p class="sub">__SUBTITULO__</p>
  <div class="heroi"><div class="numero">__HEROI__</div><div class="legenda">__HEROI_LEGENDA__</div></div>

  <h2>Onde deve terminar</h2>
  <p class="nota-secao">Probabilidade de cada posição final (modelo principal), com o intervalo de 95% da incerteza dos parâmetros.</p>
  <div class="rolagem">__SVG_POSICOES__</div>
  <div class="legenda-chaves">
    <span class="chave"><i class="z4"></i>Z4 (17º ao 20º lugar)</span>
    <span class="chave"><i class="resto"></i>Fora do Z4</span>
    __CHAVE_IC__
  </div>

  __SECAO_MODELOS__

  <h2>Ficha da simulação</h2>
  __FICHA__

  <button id="alternar" type="button" aria-expanded="false" aria-controls="tabela">Ver como tabela</button>
  <table id="tabela" hidden>
    <thead><tr><th>Posição final</th>__CABECALHO_TABELA__<th>Zona</th></tr></thead>
    <tbody>__LINHAS__</tbody>
  </table>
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

const botao = document.getElementById('alternar'), tabela = document.getElementById('tabela');
botao.addEventListener('click', () => {
  tabela.hidden = !tabela.hidden;
  botao.setAttribute('aria-expanded', String(!tabela.hidden));
  botao.textContent = tabela.hidden ? 'Ver como tabela' : 'Esconder tabela';
});
</script>
</body>
</html>
"""

CHAVE_IC = ('<span class="chave"><svg viewBox="0 0 10 14" aria-hidden="true"><path class="ic" '
            'd="M5,1 V13 M1,1 H9 M1,13 H9"/></svg>Intervalo de 95% (incerteza dos parâmetros)</span>')


def main():
    time = sys.argv[1] if len(sys.argv) > 1 else "Corinthians"
    d = carregar(time)
    probs, ic, ic_z4, modelos = d["probs"], d["ic"], d["ic_z4"], d["modelos"]
    T = len(probs)
    p_z4 = sum(probs[-ZONA_Z4:])
    mais_provavel = max(range(T), key=lambda i: probs[i])
    nome = html.escape(time)

    legenda = (f"de chance de terminar no Z4 (17º ao 20º), no modelo principal. "
               f"Posição mais provável: {mais_provavel + 1}º ({pct(probs[mais_provavel])}).")
    if modelos:
        zs = [m["z4"] for m in modelos]
        legenda += f"<br>Entre os {len(modelos)} modelos: <b>{pct(min(zs))} a {pct(max(zs))}</b>."
    if ic_z4:
        legenda += f"<br>Intervalo de 95% (bootstrap): <b>{pct(ic_z4[0])} a {pct(ic_z4[1])}</b>."

    meta = d["meta"]
    partes_sub = [f"{milhar(d['n'])} simulações"]
    if meta:
        partes_sub += [f"{meta['jogos_restantes']} jogos por simular", f"dados até {meta['dados_ate']}"]
    if modelos:
        partes_sub.append(f"{len(modelos)} modelos comparados")
    subtitulo = " · ".join(partes_sub)

    cab = '<th class="num">Probabilidade</th>' + ('<th class="num">Intervalo de 95%</th>' if ic else "")
    linhas = ""
    for i, p in enumerate(probs):
        cel_ic = f'<td class="num">{pct(ic[i][0])} a {pct(ic[i][1])}</td>' if ic else ""
        linhas += (f'<tr><td>{i + 1}º</td><td class="num">{pct(p)}</td>{cel_ic}'
                   f'<td>{"Z4" if i >= T - ZONA_Z4 else ""}</td></tr>')
    if modelos:   # tabela por modelo: o mesmo valor do gráfico, sem precisar de tooltip
        cab_m = "".join(f'<th class="num">{html.escape(m["nome"])}</th>' for m in modelos)
        cab = f'<th class="num">Principal</th>' + ('<th class="num">Intervalo de 95%</th>' if ic else "") + cab_m
        linhas = ""
        for i, p in enumerate(probs):
            cel_ic = f'<td class="num">{pct(ic[i][0])} a {pct(ic[i][1])}</td>' if ic else ""
            cel_m = "".join(f'<td class="num">{pct(m["probs"][i])}</td>' for m in modelos)
            linhas += (f'<tr><td>{i + 1}º</td><td class="num">{pct(p)}</td>{cel_ic}{cel_m}'
                       f'<td>{"Z4" if i >= T - ZONA_Z4 else ""}</td></tr>')

    secao_modelos = ""
    if modelos:
        secao_modelos = ('<h2>Chance de Z4 em cada modelo</h2>'
                         '<p class="nota-secao">Os modelos discordam por usarem informação diferente: gols dos jogos ou odds de '
                         'fechamento. A faixa sombreada vai do menor ao maior valor.</p>'
                         f'<div class="rolagem">{svg_modelos(d)}</div>')

    nota = ("Estimativa probabilística, não uma previsão. O intervalo de 95% mostra só o efeito de a força dos times ser "
            "estimada com poucos jogos; não inclui lesões, motivação, rodízio nem erro do próprio modelo.")
    conteudo = {
        "__TITULO__": f"{nome}: onde deve terminar o campeonato",
        "__SUBTITULO__": subtitulo,
        "__HEROI__": pct(p_z4),
        "__HEROI_LEGENDA__": legenda,
        "__SVG_POSICOES__": svg_posicoes(d),
        "__CHAVE_IC__": CHAVE_IC if ic else "",
        "__SECAO_MODELOS__": secao_modelos,
        "__FICHA__": ficha(d, p_z4),
        "__CABECALHO_TABELA__": cab,
        "__LINHAS__": linhas,
        "__NOTA__": nota,
    }
    saida = MODELO
    for chave, valor in conteudo.items():
        saida = saida.replace(chave, valor)

    PASTA_SAIDA.mkdir(exist_ok=True)
    arquivo = PASTA_SAIDA / f"z4_{time.lower().replace(' ', '_')}.html"
    arquivo.write_text(saida, encoding="utf-8")
    faltam = [n for n, ok in (("intervalos (experimentos/intervalo_confianca.py)", ic), ("modelos (experimentos/forcas_do_mercado.py)", modelos)) if not ok]
    print(f"Gráfico salvo em {arquivo}" + (f"  [sem: {', '.join(faltam)}]" if faltam else ""))


if __name__ == "__main__":
    main()
