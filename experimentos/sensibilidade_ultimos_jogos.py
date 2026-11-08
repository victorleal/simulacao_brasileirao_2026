"""
Teste de sensibilidade: quanto as probabilidades mudam se a força de cada time
(ataque e defesa) for calculada só com os seus ÚLTIMOS N jogos, em vez da temporada inteira?

Usa o atalho (ataque = gols marcados / média da liga, defesa = gols sofridos / média da liga),
que foi o melhor no backtest, mais a correção de Dixon-Coles com o rho da temporada inteira.
Reaproveita as funções de ajuste_mle_backtest.py.

Isto NÃO diz qual versão é a correta: só mostra o quanto o resultado depende da premissa
"a força do time é constante na temporada".

Como rodar:
    python experimentos/sensibilidade_ultimos_jogos.py
"""

import numpy as np
import pandas as pd

import ajuste_mle_backtest as m

JANELAS = [None, 20, 12, 8]  # None = todos os jogos da temporada (34)


def forcas_ultimos_n(jogos, times, indice, n):
    """Ataque e defesa (formato do atalho) usando só os últimos n jogos de cada time."""
    T = len(times)
    # uma linha por (time, jogo): gols marcados e sofridos por esse time, em ordem de data
    casa = pd.DataFrame({"time": jogos["mandante"], "data": jogos["data"],
                         "pro": jogos["gols_mandante"], "contra": jogos["gols_visitante"]})
    fora = pd.DataFrame({"time": jogos["visitante"], "data": jogos["data"],
                         "pro": jogos["gols_visitante"], "contra": jogos["gols_mandante"]})
    long = pd.concat([casa, fora]).sort_values("data", kind="stable")
    if n is not None:
        long = long.groupby("time").tail(n)

    por_time = long.groupby("time")[["pro", "contra"]].mean().reindex(times)
    media_casa, media_fora = jogos["gols_mandante"].mean(), jogos["gols_visitante"].mean()
    media_liga = (media_casa + media_fora) / 2   # média da liga: sempre da temporada inteira
    ataque = por_time["pro"].to_numpy() / media_liga
    defesa = por_time["contra"].to_numpy() / media_liga
    return ataque, defesa, media_casa, media_fora


def main():
    jogos = m.carregar_dados()
    times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
    T = len(times)
    indice = {t: i for i, t in enumerate(times)}
    c = jogos["mandante"].map(indice).to_numpy()
    f = jogos["visitante"].map(indice).to_numpy()
    x, y = jogos["gols_mandante"].to_numpy(), jogos["gols_visitante"].to_numpy()

    rho = m.ajustar_razao(T, c, f, x, y, com_rho=True)[4]  # mesmo rho em todas as janelas
    print(f"rho (temporada inteira): {rho:.3f}\n")

    resultados, forcas = {}, {}
    for n in JANELAS:
        ataque, defesa, mc, mf = forcas_ultimos_n(jogos, times, indice, n)
        # converte para a parametrização de simular():  lambda = exp(h + a[casa] + b[fora])
        a, b, h = np.log(ataque * mf), np.log(defesa), np.log(mc / mf)
        nome = "34 (todos)" if n is None else str(n)
        resultados[nome] = m.simular(jogos, times, indice, a, b, h, rho, imprimir=False)
        forcas[nome] = (ataque, defesa)

    nomes = list(resultados)
    base = resultados[nomes[0]]

    print("Probabilidade de rebaixamento (Z4) conforme os últimos N jogos usados:\n")
    z4 = pd.DataFrame({f"N={k}": v["z4"] for k, v in resultados.items()})
    z4.insert(0, "pts_hoje", base["pts_hoje"])
    z4 = z4.sort_values(z4.columns[1], ascending=False)
    print(z4.to_string(formatters={c: "{:.1%}".format for c in z4.columns[1:]}))

    print("\nProbabilidade de título:\n")
    titulo = pd.DataFrame({f"N={k}": v["titulo"] for k, v in resultados.items()}).loc[["Flamengo RJ", "Palmeiras"]]
    print(titulo.to_string(formatters={c: "{:.1%}".format for c in titulo.columns}))

    print("\nCorinthians: força usada em cada janela (ataque / defesa; defesa > 1 = fraca):")
    i = indice["Corinthians"]
    for k, (at, de) in forcas.items():
        print(f"  N={k:<11} ataque {at[i]:.2f}  defesa {de[i]:.2f}")


if __name__ == "__main__":
    main()
