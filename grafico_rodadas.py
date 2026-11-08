"""
Página com os placares simulados mais prováveis de todos os jogos que faltam, rodada a rodada, com alguns
times em destaque.

Para cada jogo mostra: os 5 placares que mais saíram nas simulações (frequência nas N simulações do modelo
principal), a chance de vitória do mandante / empate / vitória do visitante (nas mesmas simulações) e a faixa
da vitória do mandante entre os 4 modelos. A página tem um filtro "só os jogos dos times em foco", uma versão em
tabela e a ficha da simulação (nº de simulações, dados, modelos).

Lê dados/placares_simulados.csv (gerado por simulacao_final.py), dados/forcas_times_modelos.csv e os
metadados. A agenda (data, hora e quem joga) vem do ESPN. O ESPN não informa o número da rodada: ele é inferido
pela ordem dos jogos de cada time (quem tem 4 jogos restantes joga as rodadas 35 a 38; um jogo entre times que
têm um jogo a mais é um jogo atrasado).

Como rodar:
    python grafico_rodadas.py                              # destaque: Grêmio, Corinthians, Vitória, Internacional, Mirassol
    python grafico_rodadas.py Gremio Mirassol Coritiba     # outros times em destaque (nomes como em dados_2026.csv)
"""

import csv
import datetime as dt
import html
import json
import math
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

from coletar_outras_competicoes import nome_brasileirao
from grafico_proximo_jogo import (ARQ_FORCAS_MODELOS, ARQ_META_MODELOS, ARQ_META_PRINCIPAL, MAX_GOLS, SERIES,
                                   URL_AGENDA, ler_json, milhar, pct, tabela_placares)

PASTA = Path(__file__).resolve().parent
ARQ_PLACARES = PASTA / "dados" / "placares_simulados.csv"
PASTA_SAIDA = PASTA / "graficos"
FOCO_PADRAO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]
CORES_FOCO = ["s1", "s2", "s3", "s4", "s5"]          # uma cor fixa por time em destaque
N_PLACARES = 5
TOTAL_RODADAS = 38
DIAS = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
EXIBICAO = {"Gremio": "Grêmio", "Vitoria": "Vitória", "Atletico-MG": "Atlético-MG", "Sao Paulo": "São Paulo",
            "Botafogo RJ": "Botafogo", "Flamengo RJ": "Flamengo", "Chapecoense-SC": "Chapecoense"}


def nome(t):
    return EXIBICAO.get(t, t)


# ----------------------------------------------------------------------
# DADOS
# ----------------------------------------------------------------------
def carregar_placares():
    """Placares sorteados por jogo: {(mandante, visitante): [(gols_m, gols_v, contagem, prob), ...]} em ordem decrescente."""
    por_jogo = defaultdict(list)
    with open(ARQ_PLACARES, encoding="utf-8") as f:
        for l in csv.DictReader(f):
            por_jogo[(l["mandante"], l["visitante"])].append(
                (int(l["gols_mandante"]), int(l["gols_visitante"]), int(l["contagem"]), float(l["prob"])))
    return {k: sorted(v, key=lambda r: -r[2]) for k, v in por_jogo.items()}


def carregar_agenda():
    """Jogos ainda não realizados no ESPN: {(mandante, visitante): datetime UTC}. Vazio se a fonte falhar."""
    hoje = dt.date.today()
    agenda = {}
    try:
        for deslocamento in range(3):
            ano, mes = divmod(hoje.year * 12 + (hoje.month - 1) + deslocamento, 12)
            req = urllib.request.Request(URL_AGENDA.format(ano=ano, mes=mes + 1), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                for ev in json.load(r).get("events", []):
                    if ev["status"]["type"]["completed"]:
                        continue
                    lados = {c["homeAway"]: nome_brasileirao(c["team"]["displayName"]) for c in ev["competitions"][0]["competitors"]}
                    agenda[(lados["home"], lados["away"])] = dt.datetime.strptime(ev["date"], "%Y-%m-%dT%H:%MZ")
    except Exception as erro:
        print(f"Aviso: não foi possível ler a agenda do ESPN ({erro}); os jogos saem sem data nem rodada.")
    return agenda


def atribuir_rodadas(jogos, agenda):
    """
    Número da rodada de cada jogo, inferido pela ordem dos jogos de cada time. Quem tem o menor número de jogos
    restantes (n_min, normalmente 4) joga as rodadas 38 - n_min + 1 até 38 em ordem de data. Um jogo entre dois
    times que têm um jogo a mais é um jogo atrasado (rodada None).
    """
    datados = sorted((j for j in jogos if j in agenda), key=lambda j: agenda[j])
    por_time = defaultdict(list)
    for j in datados:
        por_time[j[0]].append(j)
        por_time[j[1]].append(j)
    if not por_time:
        return {}
    n_min = min(len(v) for v in por_time.values())
    primeira = TOTAL_RODADAS - n_min + 1
    rodadas = {}
    for j in datados:
        casa, fora = j
        if len(por_time[casa]) == n_min:
            rodadas[j] = primeira + por_time[casa].index(j)
        elif len(por_time[fora]) == n_min:
            rodadas[j] = primeira + por_time[fora].index(j)
        else:
            rodadas[j] = None            # jogo atrasado
    # conferência: ninguém pode jogar duas vezes na mesma rodada
    vistos = defaultdict(set)
    for j, r in rodadas.items():
        for t in j:
            if r is not None and r in vistos[t]:
                print(f"Aviso: {nome(t)} aparece duas vezes na rodada {r}; a inferência de rodadas pode estar errada.")
            vistos[t].add(r)
    return rodadas


def modelos_do_jogo(casa, fora, forcas_m, meta_modelos, rho):
    """Chance de vitória do mandante, empate e vitória do visitante em cada modelo (cálculo direto, sem simulação)."""
    saida = []
    for i, mdl in enumerate(meta_modelos.get("modelos", [])):
        fm = forcas_m.get(mdl["id"], {})
        if casa not in fm or fora not in fm:
            continue
        a_c, b_c, h = fm[casa]
        a_f, b_f, _ = fm[fora]
        P = tabela_placares(math.exp(h + a_c + b_f), math.exp(a_f + b_c), rho)
        v = sum(P[x][y] for x in range(MAX_GOLS + 1) for y in range(MAX_GOLS + 1) if x > y)
        e = sum(P[x][x] for x in range(MAX_GOLS + 1))
        saida.append({"nome": mdl["nome"], "serie": SERIES[i % 4], "v": v, "e": e, "d": 1 - v - e})
    return saida


# ----------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------
def linhas_json(linhas):
    return html.escape(json.dumps(linhas, ensure_ascii=False), quote=True)


def cartao(jogo, placares, quando, foco, modelos, n):
    casa, fora = jogo
    total = sum(r[2] for r in placares)
    p_v = sum(r[2] for r in placares if r[0] > r[1]) / n
    p_e = sum(r[2] for r in placares if r[0] == r[1]) / n
    p_d = 1 - p_v - p_e
    chips = "".join(f'<span class="chip"><i class="{CORES_FOCO[foco.index(t)]}"></i>{html.escape(nome(t))}</span>'
                    for t in jogo if t in foco)
    em_foco = any(t in foco for t in jogo)
    estilo_borda = f' style="--borda-foco: var(--{CORES_FOCO[foco.index(next(t for t in jogo if t in foco))]})"' if em_foco else ""

    def nome_html(t):
        return f'<span class="nome{" destaque" if t in foco else ""}">{html.escape(nome(t))}</span>'

    linhas_placar = ""
    for gm, gv, cont, p in placares[:N_PLACARES]:
        resultado = "c-casa" if gm > gv else "c-fora" if gm < gv else "c-empate"
        rotulo = f"{nome(casa)} vence" if gm > gv else f"{nome(fora)} vence" if gm < gv else "Empate"
        dados = linhas_json([[rotulo, pct(p), resultado], ["Saiu em", f"{milhar(cont)} de {milhar(n)}", ""]])
        linhas_placar += (
            f'<li class="alvo" tabindex="0" data-titulo="{html.escape(f"{nome(casa)} {gm} x {gv} {nome(fora)}")}" data-linhas="{dados}">'
            f'<span class="placar">{gm} x {gv}</span>'
            f'<span class="trilho"><span class="barra {resultado}" style="width:{p / (placares[0][2] / n) * 100:.1f}%"></span></span>'
            f'<span class="pct">{pct(p)}</span></li>')

    faixa = ""
    if modelos:
        vs = [m["v"] for m in modelos]
        faixa = (f'<p class="modelos">Vitória do mandante nos {len(modelos)} modelos: '
                 f'<b>{pct(min(vs), 0)} a {pct(max(vs), 0)}</b></p>')
    return (
        f'<article class="jogo{" foco" if em_foco else ""}" data-foco="{int(em_foco)}"{estilo_borda}>'
        f'<header><div class="times">{nome_html(casa)} <span class="x">x</span> {nome_html(fora)}</div>'
        f'<div class="quando">{quando}</div></header>'
        f'{f"<div class=chips>{chips}</div>" if chips else ""}'
        f'<div class="resultado" role="img" aria-label="{html.escape(nome(casa))} vence {pct(p_v)}, empate {pct(p_e)}, '
        f'{html.escape(nome(fora))} vence {pct(p_d)}">'
        f'<div class="c-casa" style="flex:{max(p_v, 0.001):.4f}"></div><div class="c-empate" style="flex:{max(p_e, 0.001):.4f}"></div>'
        f'<div class="c-fora" style="flex:{max(p_d, 0.001):.4f}"></div></div>'
        f'<div class="vde"><span>{pct(p_v)}</span><span>{pct(p_e)}</span><span>{pct(p_d)}</span></div>'
        f'<ul class="placares">{linhas_placar}</ul>{faixa}</article>')


def ficha(meta, meta_modelos, n, foco):
    itens = [("Simulações", f"{milhar(n)} (modelo principal); cada jogo é sorteado de forma independente"),
             ("O que são os placares", "frequência com que cada placar saiu nas simulações; o placar mais provável de um jogo "
                                       "costuma ter só 10% a 15%, porque há muitos placares possíveis")]
    if meta:
        itens.append(("Dados", f"até {meta['dados_ate']}: {meta['jogos_realizados']} jogos realizados, "
                               f"{meta['jogos_restantes']} por simular (temporada {meta['temporada']})"))
        compl = meta.get("jogos_complementados") or []
        if compl:
            itens.append(("Resultados do ESPN", "o football-data ainda não tinha: " + "; ".join(
                f"{nome(j['mandante'])} {j['gols_mandante']} x {j['gols_visitante']} {nome(j['visitante'])} ({j['data']})" for j in compl)))
        itens.append(("Semente · ρ", f"{meta['semente']} · {meta['rho']:.3f}".replace(".", ",", 1)))
        itens.append(("Gerado em", f"{dt.datetime.fromisoformat(meta['gerado_em']):%d/%m/%Y às %H:%M}"))
    itens.append(("Rodadas", "o ESPN não informa o número da rodada; ele é inferido pela ordem dos jogos de cada time"))
    itens.append(("Em destaque", ", ".join(nome(t) for t in foco)))
    linhas = "".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>" for k, v in itens)
    if meta_modelos.get("modelos"):
        linhas += ("<dt>Modelos (faixa)</dt><dd><ul class=\"modelos-lista\">" + "".join(
            f'<li><i class="{SERIES[i % 4]}"></i><span><b>{html.escape(m["nome"])}</b>: {html.escape(m["descricao"])}</span></li>'
            for i, m in enumerate(meta_modelos["modelos"])) + "</ul></dd>")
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
  --grade: #e1e0d9; --borda: rgba(11,11,11,0.10); --hover: rgba(11,11,11,0.05);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4;
  --c-casa: #2a78d6; --c-fora: #eb6834; --c-empate: #c9c8c0;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19;
    --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #898781;
    --grade: #2c2c2a; --borda: rgba(255,255,255,0.10); --hover: rgba(255,255,255,0.06);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181;
    --c-casa: #3987e5; --c-fora: #d95926; --c-empate: #55544f;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19;
  --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #898781;
  --grade: #2c2c2a; --borda: rgba(255,255,255,0.10); --hover: rgba(255,255,255,0.06);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181;
  --c-casa: #3987e5; --c-fora: #d95926; --c-empate: #55544f;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px; background: var(--page); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.pagina { position: relative; max-width: 1040px; margin: 0 auto; }
.topo { background: var(--surface); border: 1px solid var(--borda); border-radius: 12px; padding: 20px; margin-bottom: 16px; }
h1 { font-size: 20px; font-weight: 600; margin: 0 0 2px; }
h2 { font-size: 15px; font-weight: 600; margin: 24px 0 8px; display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
h2 small { color: var(--ink-2); font-weight: 400; font-size: 13px; }
.sub { color: var(--ink-2); font-size: 14px; margin: 0 0 12px; }
.controles { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
button { font: inherit; font-size: 13px; color: var(--ink-2); background: none; border: 1px solid var(--borda);
  border-radius: 8px; padding: 6px 12px; cursor: pointer; }
button:hover { background: var(--hover); }
button[aria-pressed="true"] { color: var(--ink); border-color: var(--ink-3); background: var(--hover); font-weight: 600; }
.legenda { display: flex; gap: 16px; flex-wrap: wrap; font-size: 13px; color: var(--ink-2); margin-top: 12px; }
.legenda .grupo { display: inline-flex; gap: 12px; flex-wrap: wrap; align-items: center; }
.chip { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; padding: 2px 8px; border: 1px solid var(--borda); border-radius: 999px; }
.chip i, .legenda i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.legenda .q { border-radius: 2px; }
.s1 { background: var(--s1); } .s2 { background: var(--s2); } .s3 { background: var(--s3); } .s4 { background: var(--s4); } .s5 { background: var(--s5); }
.c-casa { background: var(--c-casa); } .c-fora { background: var(--c-fora); } .c-empate { background: var(--c-empate); }
.grade-jogos { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 12px; }
.jogo { background: var(--surface); border: 1px solid var(--borda); border-radius: 12px; padding: 14px 14px 12px; }
.jogo.foco { border-left: 4px solid var(--borda-foco, var(--s1)); }
.jogo header { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; flex-wrap: wrap; }
.times { font-size: 15px; } .times .nome { color: var(--ink-2); } .times .nome.destaque { color: var(--ink); font-weight: 700; }
.times .x { color: var(--ink-3); padding: 0 2px; }
.quando { color: var(--ink-3); font-size: 12px; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
.resultado { display: flex; gap: 2px; height: 10px; margin-top: 10px; }
.resultado div:first-child { border-radius: 5px 0 0 5px; } .resultado div:last-child { border-radius: 0 5px 5px 0; }
.vde { display: flex; justify-content: space-between; font-size: 12px; color: var(--ink-2); margin: 3px 0 8px; font-variant-numeric: tabular-nums; }
.placares { list-style: none; margin: 0; padding: 0; display: grid; gap: 2px; }
.placares li { display: grid; grid-template-columns: 44px 1fr 48px; align-items: center; gap: 8px; padding: 3px 4px; border-radius: 6px; outline: none; }
.placares li:hover, .placares li:focus-visible { background: var(--hover); }
.placar { font-size: 13px; font-weight: 600; color: var(--ink-2); font-variant-numeric: tabular-nums; }
.trilho { height: 14px; }
.barra { display: block; height: 14px; border-radius: 0 4px 4px 0; }
.pct { font-size: 12px; text-align: right; font-variant-numeric: tabular-nums; }
.modelos { font-size: 12px; color: var(--ink-2); margin: 8px 0 0; } .modelos b { color: var(--ink); font-weight: 600; }
[data-filtro="foco"] .jogo:not(.foco) { display: none; }
.secao.vazia { display: none; }
.ficha { display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; font-size: 13px; margin: 8px 0 0;
  padding: 12px 14px; background: var(--hover); border-radius: 8px; }
.ficha dt { color: var(--ink-2); font-weight: 600; } .ficha dd { margin: 0; }
.ficha ul { margin: 0; padding: 0; list-style: none; display: grid; gap: 4px; }
.ficha li { display: flex; gap: 8px; align-items: baseline; } .ficha li i { width: 10px; height: 10px; border-radius: 2px; flex: none; }
.ficha li span { color: var(--ink-2); } .ficha li b { color: var(--ink); }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 10px; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grade); }
th { color: var(--ink-2); font-weight: 600; } td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.foco td:first-child { box-shadow: inset 3px 0 var(--borda-foco, var(--s1)); }
.nota { color: var(--ink-3); font-size: 12px; margin: 14px 0 0; }
#tip { position: absolute; pointer-events: none; opacity: 0; transition: opacity .08s; z-index: 5;
  background: var(--surface); border: 1px solid var(--borda); border-radius: 8px; padding: 8px 10px;
  box-shadow: 0 4px 14px rgba(0,0,0,.12); font-size: 13px; white-space: nowrap; }
#tip .t { color: var(--ink-2); margin-bottom: 4px; } #tip .l { display: flex; align-items: center; gap: 8px; }
#tip .l i { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
#tip .l b { font-size: 15px; font-weight: 600; margin-left: auto; padding-left: 12px; }
[hidden] { display: none; }
@media (max-width: 560px) { .ficha { grid-template-columns: 1fr; } .grade-jogos { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main class="pagina" data-filtro="todos">
  <section class="topo">
    <h1>__TITULO__</h1>
    <p class="sub">__SUBTITULO__</p>
    <div class="legenda">
      <span class="grupo"><b>Em destaque:</b> __CHIPS__</span>
      <span class="grupo"><b>Barras e placares:</b>
        <span class="chip"><i class="q c-casa"></i>vitória do mandante</span>
        <span class="chip"><i class="q c-empate"></i>empate</span>
        <span class="chip"><i class="q c-fora"></i>vitória do visitante</span></span>
    </div>
    <div class="controles">
      <button type="button" id="todos" aria-pressed="true">Todos os jogos (__N_JOGOS__)</button>
      <button type="button" id="foco" aria-pressed="false">Só jogos dos times em destaque (__N_FOCO__)</button>
      <button type="button" id="tabela-btn" aria-expanded="false" aria-controls="tabela">Ver como tabela</button>
    </div>
  </section>

  __SECOES__

  <section id="tabela" hidden>
    <h2>Todos os jogos em tabela</h2>
    <table><thead><tr><th>Rodada</th><th>Data</th><th>Jogo</th><th>Placar mais provável</th>
      <th class="num">Mandante vence</th><th class="num">Empate</th><th class="num">Visitante vence</th><th>Faixa (mandante vence)</th></tr></thead>
    <tbody>__LINHAS__</tbody></table>
  </section>

  <h2>Ficha da simulação</h2>
  __FICHA__
  <p class="nota">__NOTA__</p>
  <div id="tip" role="status"></div>
</main>
<script>
const pagina = document.querySelector('.pagina');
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
  const r = pagina.getBoundingClientRect();
  tip.style.left = Math.min(Math.max(x - r.left + 14, 0), r.width - tip.offsetWidth) + 'px';
  tip.style.top = Math.max(y - r.top - tip.offsetHeight - 10, 0) + 'px';
  tip.style.opacity = 1;
}
document.querySelectorAll('.alvo').forEach(g => {
  g.addEventListener('pointermove', e => mostrar(g, e.clientX, e.clientY));
  g.addEventListener('pointerleave', () => tip.style.opacity = 0);
  g.addEventListener('focus', () => { const b = g.getBoundingClientRect(); mostrar(g, b.left + b.width / 2, b.top + 20); });
  g.addEventListener('blur', () => tip.style.opacity = 0);
});

function filtrar(modo) {
  pagina.dataset.filtro = modo;
  document.getElementById('todos').setAttribute('aria-pressed', String(modo === 'todos'));
  document.getElementById('foco').setAttribute('aria-pressed', String(modo === 'foco'));
  document.querySelectorAll('.secao').forEach(s => {
    s.classList.toggle('vazia', modo === 'foco' && !s.querySelector('.jogo.foco'));
  });
  document.querySelectorAll('#tabela tbody tr').forEach(tr => { tr.hidden = modo === 'foco' && !tr.classList.contains('foco'); });
}
document.getElementById('todos').addEventListener('click', () => filtrar('todos'));
document.getElementById('foco').addEventListener('click', () => filtrar('foco'));

const btnTabela = document.getElementById('tabela-btn'), tabela = document.getElementById('tabela');
btnTabela.addEventListener('click', () => {
  tabela.hidden = !tabela.hidden;
  btnTabela.setAttribute('aria-expanded', String(!tabela.hidden));
  btnTabela.textContent = tabela.hidden ? 'Ver como tabela' : 'Esconder tabela';
});
</script>
</body>
</html>
"""


def quando_texto(d):
    local = d - dt.timedelta(hours=3)        # UTC -> Brasília
    return f"{DIAS[local.weekday()]} {local:%d/%m} · {local:%H:%M}"


def main():
    foco = sys.argv[1:] or FOCO_PADRAO
    placares = carregar_placares()
    meta = ler_json(ARQ_META_PRINCIPAL)
    meta_modelos = ler_json(ARQ_META_MODELOS)
    n = meta.get("n_simulacoes") or sum(r[2] for r in next(iter(placares.values())))
    rho = meta.get("rho", -0.1)

    forcas_m = {}
    if ARQ_FORCAS_MODELOS.exists():
        with open(ARQ_FORCAS_MODELOS, encoding="utf-8") as f:
            for l in csv.DictReader(f):
                forcas_m.setdefault(l["modelo"], {})[l["time"]] = (float(l["a"]), float(l["b"]), float(l["h"]))

    jogos = list(placares)
    agenda = carregar_agenda()
    rodadas = atribuir_rodadas(jogos, agenda)
    modelos = {j: modelos_do_jogo(j[0], j[1], forcas_m, meta_modelos, rho) for j in jogos}

    # agrupa: rodada -> jogos em ordem de data (jogos sem rodada conhecida vão para "atrasados" ou "sem data")
    grupos = defaultdict(list)
    for j in jogos:
        if j not in agenda:
            chave = "sem data"
        else:
            chave = rodadas.get(j)
            chave = "atrasado" if chave is None else chave
        grupos[chave].append(j)
    ordem = sorted((k for k in grupos if isinstance(k, int))) + [k for k in ("atrasado", "sem data") if k in grupos]
    for k in grupos:
        grupos[k].sort(key=lambda j: agenda.get(j, dt.datetime.max))

    secoes, linhas = "", ""
    n_foco = 0
    for k in ordem:
        gs = grupos[k]
        datas = [agenda[j] - dt.timedelta(hours=3) for j in gs if j in agenda]
        if isinstance(k, int):
            titulo = f"Rodada {k}"
        elif k == "atrasado":
            titulo = "Jogo atrasado (rodada anterior)" if len(gs) == 1 else "Jogos atrasados (rodadas anteriores)"
        else:
            titulo = "Sem data definida"
        faixa_datas = ""
        if datas:
            a, b = min(datas), max(datas)
            faixa_datas = f"{a:%d/%m}" if a.date() == b.date() else f"{a:%d/%m} a {b:%d/%m}"
        cartoes = "".join(cartao(j, placares[j], quando_texto(agenda[j]) if j in agenda else "data a definir", foco,
                                 modelos[j], n) for j in gs)
        secoes += (f'<section class="secao"><h2>{titulo} <small>{faixa_datas} · {len(gs)} jogo{"s" if len(gs) > 1 else ""}</small></h2>'
                   f'<div class="grade-jogos">{cartoes}</div></section>')
        for j in gs:
            pl = placares[j]
            p_v = sum(r[2] for r in pl if r[0] > r[1]) / n
            p_e = sum(r[2] for r in pl if r[0] == r[1]) / n
            em_foco = any(t in foco for t in j)
            n_foco += em_foco
            top = pl[0]
            vs = [m["v"] for m in modelos[j]]
            estilo = (f' style="--borda-foco: var(--{CORES_FOCO[foco.index(next(t for t in j if t in foco))]})"' if em_foco else "")
            linhas += (f'<tr class="{"foco" if em_foco else ""}"{estilo}>'
                       f'<td>{k if isinstance(k, int) else "atrasado" if k == "atrasado" else "-"}</td>'
                       f'<td>{quando_texto(agenda[j]) if j in agenda else "-"}</td>'
                       f'<td>{html.escape(nome(j[0]))} x {html.escape(nome(j[1]))}</td>'
                       f'<td>{top[0]} x {top[1]} ({pct(top[3])})</td>'
                       f'<td class="num">{pct(p_v)}</td><td class="num">{pct(p_e)}</td><td class="num">{pct(1 - p_v - p_e)}</td>'
                       f'<td>{pct(min(vs), 0) + " a " + pct(max(vs), 0) if vs else "-"}</td></tr>')

    chips = "".join(f'<span class="chip"><i class="{CORES_FOCO[i]}"></i>{html.escape(nome(t))}</span>' for i, t in enumerate(foco))
    partes_sub = [f"{len(jogos)} jogos por simular", f"{milhar(n)} simulações"]
    if meta:
        partes_sub.append(f"dados até {meta['dados_ate']}")
    nota = ("Estimativa probabilística, não uma previsão. Placares individuais têm probabilidade baixa: o importante "
            "é o conjunto (quem tende a vencer e com que margem). A faixa entre modelos mostra o quanto a "
            "chance de vitória do mandante depende de como a força dos times é estimada.")
    conteudo = {
        "__TITULO__": f"Placares simulados dos {len(jogos)} jogos que faltam",
        "__SUBTITULO__": " · ".join(partes_sub),
        "__CHIPS__": chips,
        "__N_JOGOS__": str(len(jogos)), "__N_FOCO__": str(n_foco),
        "__SECOES__": secoes, "__LINHAS__": linhas,
        "__FICHA__": ficha(meta, meta_modelos, n, foco), "__NOTA__": nota,
    }
    saida = MODELO
    for chave, valor in conteudo.items():
        saida = saida.replace(chave, valor)
    PASTA_SAIDA.mkdir(exist_ok=True)
    arquivo = PASTA_SAIDA / "rodadas.html"
    arquivo.write_text(saida, encoding="utf-8")
    print(f"{len(jogos)} jogos em {len(ordem)} grupos ({', '.join(str(k) for k in ordem)}); "
          f"{n_foco} com algum time em destaque. Página salva em {arquivo}")


if __name__ == "__main__":
    main()
