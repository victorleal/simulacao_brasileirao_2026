"""
Uma execução da grade de simulações: N simulações dos 41 jogos que faltam, com o modelo atual, uma semente.

NÃO sobrescreve os arquivos do modelo principal: grava só dados/grade_simulacoes/z4_N<N>_s<semente>.csv
(posição final de cada time: Z4 e título). Serve para medir quanto a probabilidade estimada varia com o número de
simulações (erro de Monte Carlo) e rodar várias execuções em paralelo.

Entradas (geradas por simulacao_final.py): dados/forcas_times.csv, dados/parametros_modelo.csv, dados/dados_2026.csv.

Como rodar (um processo por N/semente; pode rodar vários ao mesmo tempo):
    python experimentos/grade_simulacoes.py --n 1000000 --semente 1
"""

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import ajuste_mle_backtest as m        # noqa: E402
import calibracao_empate as ce         # noqa: E402

SAIDA = RAIZ / "dados" / "grade_simulacoes"


def argumento(nome, padrao):
    return type(padrao)(sys.argv[sys.argv.index(nome) + 1]) if nome in sys.argv else padrao


def main():
    n_sim = argumento("--n", 1_000_000)
    semente = argumento("--semente", 1)
    inicio = time.time()
    forcas = pd.read_csv(RAIZ / "dados" / "forcas_times.csv", index_col=0)
    par = pd.read_csv(RAIZ / "dados" / "parametros_modelo.csv").iloc[0]
    jogos = pd.read_csv(RAIZ / "dados" / "dados_2026.csv")
    mc, mf, rho = float(par["media_casa"]), float(par["media_fora"]), float(par["rho"])

    times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
    idx = {t: i for i, t in enumerate(times)}
    T = len(times)
    jogados = set(zip(jogos["mandante"], jogos["visitante"]))
    restantes = [(a, b) for a, b in itertools.permutations(times, 2) if (a, b) not in jogados]
    J = len(restantes)
    rc = np.array([idx[a] for a, _ in restantes])
    rf = np.array([idx[b] for _, b in restantes])
    lam = np.array([forcas.loc[a, "ataque"] * forcas.loc[b, "defesa"] * mc for a, b in restantes])
    mu = np.array([forcas.loc[b, "ataque"] * forcas.loc[a, "defesa"] * mf for a, b in restantes])
    P = m.tabela_placares(lam, mu, rho).reshape(J, -1)

    pts, vit, gp, gcn = (np.zeros(T) for _ in range(4))
    for _, j in jogos.iterrows():
        for t, pro, con in ((j["mandante"], j["gols_mandante"], j["gols_visitante"]),
                            (j["visitante"], j["gols_visitante"], j["gols_mandante"])):
            i = idx[t]
            gp[i] += pro
            gcn[i] += con
            pts[i] += 3 if pro > con else 1 if pro == con else 0
            vit[i] += pro > con
    base_tab = {"pts": pts, "vit": vit, "gp": gp, "gc": gcn}

    cont, _ = ce.simular_2026(P, rc, rf, base_tab, T, n_sim, semente)
    seg = time.time() - inicio
    SAIDA.mkdir(parents=True, exist_ok=True)
    saida = SAIDA / f"z4_N{n_sim}_s{semente}.csv"
    pd.DataFrame({"time": times, "n_simulacoes": n_sim, "semente": semente,
                  "z4": cont[:, T - 4:].sum(axis=1) / n_sim, "titulo": cont[:, 0] / n_sim,
                  "segundos": round(seg, 1)}).to_csv(saida, index=False)
    print(f"N = {n_sim:,} semente {semente}: {J} jogos, {seg:.1f} s -> {saida.name}".replace(",", "."))


if __name__ == "__main__":
    main()
