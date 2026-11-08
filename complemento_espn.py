"""
Complementa os resultados do football-data com jogos do Brasileirão já encerrados no ESPN.

O football-data atualiza com atraso: um jogo pode já ter acontecido e ainda não estar no CSV (foi o caso de
Vitória 0 x 3 Fluminense, de 06/11/2026). Sem esse complemento, o modelo trataria um jogo que já foi disputado
como "a simular" e ignoraria o resultado na tabela. Esta função consulta a agenda do ESPN (a mesma fonte de
coletar_outras_competicoes.py) e devolve os jogos encerrados que ainda não estão nos resultados.

Só consulta o mês atual e o anterior e só devolve jogos cujo par (mandante, visitante) ainda não existe na
temporada (cada par se enfrenta uma vez por campeonato). Se o ESPN não responder, avisa e devolve lista vazia:
as rodadas continuam funcionando só com o football-data.
"""

import datetime as dt
import json
import urllib.request

from coletar_outras_competicoes import nome_brasileirao

URL_AGENDA = "https://site.api.espn.com/apis/site/v2/sports/soccer/bra.1/scoreboard?dates={ano}{mes:02d}&limit=1000"


def jogos_faltantes(pares_existentes):
    """Jogos encerrados no ESPN (mês atual e anterior) cujo par (mandante, visitante) não está em pares_existentes.

    Devolve uma lista de dicts: data (datetime em UTC), mandante, visitante, gols_mandante, gols_visitante.
    """
    hoje = dt.date.today()
    meses = []
    for deslocamento in (1, 0):                      # mês anterior e mês atual
        total = hoje.year * 12 + (hoje.month - 1) - deslocamento
        ano, mes = divmod(total, 12)
        meses.append((ano, mes + 1))

    achados = {}
    try:
        for ano, mes in meses:
            req = urllib.request.Request(URL_AGENDA.format(ano=ano, mes=mes), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                eventos = json.load(r).get("events", [])
            for ev in eventos:
                if not ev["status"]["type"]["completed"]:
                    continue
                lados = {c["homeAway"]: c for c in ev["competitions"][0]["competitors"]}
                par = (nome_brasileirao(lados["home"]["team"]["displayName"]),
                       nome_brasileirao(lados["away"]["team"]["displayName"]))
                if par in pares_existentes or par in achados:
                    continue
                achados[par] = {
                    "data": dt.datetime.strptime(ev["date"], "%Y-%m-%dT%H:%MZ"),
                    "mandante": par[0], "visitante": par[1],
                    "gols_mandante": int(lados["home"]["score"]), "gols_visitante": int(lados["away"]["score"]),
                }
    except Exception as erro:                        # sem rede ou fonte fora do ar: segue só com o football-data
        print(f"Aviso: não foi possível consultar o ESPN para complementar os resultados ({erro}).")
        return []
    return sorted(achados.values(), key=lambda j: j["data"])
