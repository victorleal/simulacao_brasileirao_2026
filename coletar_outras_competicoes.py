"""
Coleta os jogos das OUTRAS competições de 2026 dos 20 times do Brasileirão.

Fonte: API pública (não documentada) do ESPN, uma consulta por competição e por mês.
Competições: Libertadores, Sul-Americana, Recopa, Copa do Brasil, Supercopa do Brasil e os
estaduais disponíveis na fonte (Carioca, Paulista, Mineiro, Gaúcho).
ATENÇÃO: os estaduais têm cobertura PARCIAL (faltam, por exemplo, Paranaense, Baiano,
Paraense e Catarinense), então times desses estados não têm os jogos estaduais na base.

Guarda só jogos em que pelo menos um dos 20 times do Brasileirão participa, inclusive jogos
já agendados e ainda não realizados (servem para saber a agenda dos jogos que faltam).

Saída: dados/outras_competicoes_2026.csv
    data_utc     horário do jogo em UTC (o Brasil é UTC-3)
    competicao   libertadores, sudamericana, recopa, copa_do_brasil, supercopa, estadual_*
    fase         fase da competição segundo a fonte (ex.: group-stage, round-of-16)
    mandante, visitante   nomes iguais aos do Brasileirão quando o time é um dos 20
    gols_*       placar (vazio se ainda não aconteceu); penaltis_* se houve disputa
    finalizado   True se o jogo já terminou

Como rodar:
    python coletar_outras_competicoes.py
"""

import csv
import json
import time
import unicodedata
import urllib.request
from pathlib import Path

PASTA_DADOS = Path(__file__).resolve().parent / "dados"
PASTA_DADOS.mkdir(exist_ok=True)
ARQ_SAIDA = PASTA_DADOS / "outras_competicoes_2026.csv"
ARQ_BRASILEIRAO = PASTA_DADOS / "dados_2026.csv"

URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{liga}/scoreboard?dates={ano}{mes:02d}&limit=1000"
ANO = 2026
MESES = range(1, 13)

COMPETICOES = {
    "conmebol.libertadores": "libertadores",
    "conmebol.sudamericana": "sudamericana",
    "conmebol.recopa": "recopa",
    "bra.copa_do_brazil": "copa_do_brasil",
    "bra.supercopa_do_brazil": "supercopa",
    "bra.camp.carioca": "estadual_carioca",
    "bra.camp.paulista": "estadual_paulista",
    "bra.camp.mineiro": "estadual_mineiro",
    "bra.camp.gaucho": "estadual_gaucho",
}

# nome (sem acento e minúsculo) usado pela fonte -> nome usado no Brasileirão (dados_2026.csv)
APELIDOS = {
    "flamengo": "Flamengo RJ", "palmeiras": "Palmeiras", "cruzeiro": "Cruzeiro",
    "fluminense": "Fluminense", "athletico paranaense": "Athletico-PR", "athletico-pr": "Athletico-PR",
    "athletico": "Athletico-PR", "bahia": "Bahia", "atletico mineiro": "Atletico-MG",
    "atletico-mg": "Atletico-MG", "santos": "Santos", "red bull bragantino": "Bragantino",
    "bragantino": "Bragantino", "sao paulo": "Sao Paulo", "vasco da gama": "Vasco", "vasco": "Vasco",
    "botafogo": "Botafogo RJ", "botafogo rj": "Botafogo RJ", "coritiba": "Coritiba",
    "mirassol": "Mirassol", "vitoria": "Vitoria", "internacional": "Internacional",
    "corinthians": "Corinthians", "gremio": "Gremio", "remo": "Remo", "clube do remo": "Remo",
    "chapecoense": "Chapecoense-SC", "chapecoense-sc": "Chapecoense-SC",
}


def sem_acento(s):
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)).lower().strip()


def nome_brasileirao(nome_fonte):
    """Nome do time no Brasileirão, ou o próprio nome da fonte se não for um dos 20."""
    return APELIDOS.get(sem_acento(nome_fonte), nome_fonte)


def baixar(liga, mes):
    req = urllib.request.Request(URL.format(liga=liga, ano=ANO, mes=mes), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r).get("events", [])


def linha_do_evento(ev, competicao):
    comp = ev["competitions"][0]
    times = {c["homeAway"]: c for c in comp["competitors"]}
    finalizado = bool(ev["status"]["type"]["completed"])

    def gols(c):
        return int(c["score"]) if finalizado and c.get("score", "") != "" else ""

    def penaltis(c):
        return c.get("shootoutScore", "")

    return {
        "data_utc": ev["date"],
        "competicao": competicao,
        "fase": ev.get("season", {}).get("slug", ""),
        "mandante": nome_brasileirao(times["home"]["team"]["displayName"]),
        "visitante": nome_brasileirao(times["away"]["team"]["displayName"]),
        "gols_mandante": gols(times["home"]),
        "gols_visitante": gols(times["away"]),
        "penaltis_mandante": penaltis(times["home"]),
        "penaltis_visitante": penaltis(times["away"]),
        "finalizado": finalizado,
    }


def times_do_brasileirao():
    with open(ARQ_BRASILEIRAO, encoding="utf-8") as f:
        jogos = list(csv.DictReader(f))
    return {j["mandante"] for j in jogos} | {j["visitante"] for j in jogos}


def main():
    meus_times = times_do_brasileirao()
    linhas, vistos = [], set()
    for liga, nome in COMPETICOES.items():
        total = 0
        for mes in MESES:
            for ev in baixar(liga, mes):
                if ev["id"] in vistos:
                    continue
                vistos.add(ev["id"])
                linha = linha_do_evento(ev, nome)
                if linha["mandante"] in meus_times or linha["visitante"] in meus_times:
                    linhas.append(linha)
                    total += 1
            time.sleep(0.3)  # não sobrecarrega a fonte
        print(f"  {nome:<20} {total} jogos com times do Brasileirão")

    linhas.sort(key=lambda l: l["data_utc"])
    with open(ARQ_SAIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=linhas[0].keys())
        w.writeheader()
        w.writerows(linhas)
    print(f"{len(linhas)} jogos salvos em {ARQ_SAIDA}")

    # conferência: quantos jogos cada time tem em cada competição
    print("\nJogos por time (realizados + agendados):")
    comps = list(COMPETICOES.values())
    print(f"{'time':<16}" + "".join(f"{c[:11]:>12}" for c in comps))
    for t in sorted(meus_times):
        cont = [sum(1 for l in linhas if l["competicao"] == c and t in (l["mandante"], l["visitante"]))
                for c in comps]
        print(f"{t:<16}" + "".join(f"{n:>12}" for n in cont))


if __name__ == "__main__":
    main()
