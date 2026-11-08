"""
Coleta as escalações do Brasileirão Série A no ESPN (API não oficial, a mesma de complemento_espn.py) para os jogos já
encerrados de 2022 a 2026: titulares, reservas que entraram, formação e, por jogador, as estatísticas do jogo (gols,
assistências, chutes, chutes no alvo, defesas, cartões).

Grava dados/escalacoes_espn.csv (uma linha por jogador por jogo). É RETOMÁVEL: jogos já gravados não são baixados de novo,
então pode rodar de novo para pegar só os jogos novos. Uma requisição por jogo, em série, com uma pausa curta entre elas.

Como rodar:
    python coletar_escalacoes_espn.py                  # 2022 a hoje
    python coletar_escalacoes_espn.py --desde 2024     # só a partir de 2024
"""

import csv
import datetime as dt
import json
import sys
import time
import urllib.request
from pathlib import Path

from coletar_outras_competicoes import nome_brasileirao

PASTA = Path(__file__).resolve().parent
SAIDA = PASTA / "dados" / "escalacoes_espn.csv"
BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/bra.1/"
CAMPOS = ["evento", "data", "mandante", "visitante", "time", "lado", "formacao", "atleta_id", "atleta", "posicao",
          "titular", "entrou", "saiu", "gols", "assistencias", "chutes", "chutes_no_alvo", "defesas", "amarelos", "vermelhos"]
PAUSA = 0.12
ESTATISTICAS = {"totalGoals": "gols", "goalAssists": "assistencias", "totalShots": "chutes", "shotsOnTarget": "chutes_no_alvo",
                "saves": "defesas", "yellowCards": "amarelos", "redCards": "vermelhos"}


def ler(url, tentativas=3):
    for i in range(tentativas):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as erro:
            if i == tentativas - 1:
                print(f"  falhou {url[-60:]}: {erro}", flush=True)
                return None
            time.sleep(2 * (i + 1))


def meses(desde):
    hoje = dt.date.today()
    ano, mes = desde, 1
    while (ano, mes) <= (hoje.year, hoje.month):
        yield f"{ano}{mes:02d}"
        ano, mes = (ano + 1, 1) if mes == 12 else (ano, mes + 1)


def linhas_do_jogo(ev, resumo):
    lados = {c["homeAway"]: nome_brasileirao(c["team"]["displayName"]) for c in ev["competitions"][0]["competitors"]}
    saida = []
    for r in resumo.get("rosters", []):
        lado = r["homeAway"]
        for p in r.get("roster", []):
            est = {s.get("name"): s.get("value", 0) for s in p.get("stats", [])}
            pos = (p.get("position") or {}).get("abbreviation", "")
            linha = {"evento": ev["id"], "data": ev["date"], "mandante": lados["home"], "visitante": lados["away"],
                     "time": lados[lado], "lado": lado, "formacao": r.get("formation", ""),
                     "atleta_id": p["athlete"]["id"], "atleta": p["athlete"]["displayName"], "posicao": pos,
                     "titular": int(bool(p.get("starter"))), "entrou": int(bool(p.get("subbedIn"))),
                     "saiu": int(bool(p.get("subbedOut")))}
            for chave, campo in ESTATISTICAS.items():
                linha[campo] = int(est.get(chave, 0) or 0)
            saida.append(linha)
    return saida


def main():
    desde = int(sys.argv[sys.argv.index("--desde") + 1]) if "--desde" in sys.argv else 2022
    feitos = set()
    if SAIDA.exists():
        with open(SAIDA, encoding="utf-8") as f:
            feitos = {l["evento"] for l in csv.DictReader(f)}
    print(f"{len(feitos)} jogos já coletados", flush=True)
    SAIDA.parent.mkdir(exist_ok=True)
    novo = not SAIDA.exists()
    total = 0
    with open(SAIDA, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if novo:
            w.writeheader()
        for ym in meses(desde):
            placar = ler(BASE + f"scoreboard?dates={ym}&limit=1000")
            if not placar:
                continue
            eventos = [e for e in placar.get("events", []) if e["status"]["type"]["completed"] and e["id"] not in feitos]
            for ev in eventos:
                resumo = ler(BASE + "summary?event=" + ev["id"])
                time.sleep(PAUSA)
                if not resumo:
                    continue
                linhas = linhas_do_jogo(ev, resumo)
                if len(linhas) < 22:                      # sem escalação publicada neste jogo
                    continue
                w.writerows(linhas)
                f.flush()
                total += 1
            print(f"{ym}: {len(eventos)} jogos novos ({total} gravados até agora)", flush=True)
    print(f"Pronto: {total} jogos novos em {SAIDA}", flush=True)


if __name__ == "__main__":
    main()
