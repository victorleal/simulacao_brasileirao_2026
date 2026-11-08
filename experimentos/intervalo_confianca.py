"""
Intervalos de incerteza das probabilidades do modelo final.

Dois tipos de incerteza:
  1. Erro de Monte Carlo: vem de usar N sorteios e não infinitos. Fórmula binomial:
     p ± 1,96 * sqrt(p (1 - p) / N). É pequeno e some aumentando N.
  2. Incerteza dos parâmetros (o que importa): ataque e defesa de cada time são estimados com
     poucos jogos. Bootstrap: refaz o cálculo da força dos times B vezes, cada vez sorteando
     COM REPOSIÇÃO os jogos usados (temporada atual + 3 anteriores, com os mesmos pesos), roda a
     simulação de cada versão e olha a variação das probabilidades entre as versões.

O bootstrap NÃO captura: erro do próprio modelo (ex.: força que muda durante a temporada,
lesões, trocas de técnico). O intervalo é um piso para a incerteza real.

Notas de método:
  - A tabela atual (pontos, saldo etc.) é fixa: só a força dos times varia entre as versões.
  - rho é mantido fixo (valor estimado no modelo final).
  - A simulação usa a mesma semente em todas as versões, então a diferença entre elas vem só
    dos parâmetros (e o ruído de Monte Carlo não infla o intervalo).

Como rodar:
    python experimentos/intervalo_confianca.py
"""

import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # para importar complemento_espn (pasta raiz)
import complemento_espn
import ajuste_mle_backtest as m
from temporadas_anteriores import JOGOS_FICTICIOS, carregar, forcas

PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"
ARQ_POSICOES_IC = PASTA_DADOS / "distribuicao_posicoes_ic.csv"   # lido por grafico_z4.py
ARQ_RESUMO_IC = PASTA_DADOS / "intervalos_z4_titulo.csv"

TEMPORADA = 2026
TEMPORADAS_ANTERIORES = 3
PESO_ANTERIOR = 0.5
with open(PASTA_DADOS / "parametros_modelo.csv", encoding="utf-8") as _f:
    RHO = float(next(csv.DictReader(_f))["rho"])   # estimado por simulacao_final.py
B = 300                   # nº de versões do bootstrap
SIMS_POR_VERSAO = 10_000
SIMS_PRINCIPAL = 200_000
NIVEL = 0.95
SEMENTE_BOOT = 7
if "--simulacoes" in sys.argv:       # nº de simulações da estimativa principal (igual ao da rodada)
    SIMS_PRINCIPAL = int(sys.argv[sys.argv.index("--simulacoes") + 1])
if "--versoes" in sys.argv:          # nº de versões do bootstrap
    B = int(sys.argv[sys.argv.index("--versoes") + 1])

TIMES_EM_FOCO = ["Gremio", "Corinthians", "Internacional", "Vitoria", "Mirassol", "Coritiba"]


def main():
    df = carregar()
    df = df[df["temporada"].between(TEMPORADA - TEMPORADAS_ANTERIORES, TEMPORADA)].reset_index(drop=True)
    # jogos já encerrados que o football-data ainda não trouxe (ver complemento_espn.py), como em simulacao_final.py
    atual = df[df["temporada"] == TEMPORADA]
    extras = complemento_espn.jogos_faltantes(set(zip(atual["mandante"], atual["visitante"])))
    if extras:
        df = pd.concat([df, pd.DataFrame({
            "temporada": TEMPORADA,
            "data": [pd.Timestamp(j["data"]).normalize() for j in extras],
            "mandante": [j["mandante"] for j in extras],
            "visitante": [j["visitante"] for j in extras],
            "gols_mandante": [j["gols_mandante"] for j in extras],
            "gols_visitante": [j["gols_visitante"] for j in extras],
        })], ignore_index=True)
        df = df.sort_values(["temporada", "data"], kind="stable").reset_index(drop=True)
    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    idx_clube = {t: i for i, t in enumerate(clubes)}
    N = len(clubes)
    c = df["mandante"].map(idx_clube).to_numpy()
    f = df["visitante"].map(idx_clube).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    peso = PESO_ANTERIOR ** (TEMPORADA - df["temporada"].to_numpy())

    jogos = df[df["temporada"] == TEMPORADA].reset_index(drop=True)
    times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
    indice = {t: i for i, t in enumerate(times)}
    ids = [idx_clube[t] for t in times]

    def simular(ii, ww, n_sims):
        at, de, mc, mf = forcas(N, c[ii], f[ii], x[ii], y[ii], ww, JOGOS_FICTICIOS)   # igual ao modelo final
        a, b, h = np.log(at[ids] * mf), np.log(de[ids]), np.log(mc / mf)
        m.N_SIMULACOES = n_sims
        return m.simular(jogos, times, indice, a, b, h, RHO, imprimir=False)

    # estimativa principal (igual a simulacao_final.py)
    todos = np.arange(len(df))
    principal = simular(todos, peso, SIMS_PRINCIPAL)
    print(f"Estimativa principal: {SIMS_PRINCIPAL:,} simulações, {len(df)} jogos na base de força")

    # bootstrap
    rng = np.random.default_rng(SEMENTE_BOOT)
    z4 = np.empty((B, len(times)))
    titulo = np.empty((B, len(times)))
    posicoes = np.empty((B, len(times), len(times)))     # [versão, time, posição]
    inicio = time.time()
    for b in range(B):
        ii = rng.integers(0, len(df), len(df))            # jogos sorteados com reposição
        r = simular(ii, peso[ii], SIMS_POR_VERSAO)
        z4[b], titulo[b] = r.loc[times, "z4"].to_numpy(), r.loc[times, "titulo"].to_numpy()
        posicoes[b] = r.attrs["distribuicao"].loc[times].to_numpy()
        if (b + 1) % 50 == 0:
            print(f"  {b + 1}/{B} versões ({time.time() - inicio:.0f}s)")

    lo, hi = 100 * (1 - NIVEL) / 2, 100 * (1 + NIVEL) / 2
    z = 1.96

    def linha(nome, p, boot):
        mc = z * np.sqrt(p * (1 - p) / SIMS_PRINCIPAL)
        a, b_ = np.percentile(boot, [lo, hi])
        return (f"{nome:<14}{p:>8.1%}{f'±{mc * 100:.2f}':>10}   [{a:>6.1%} a {b_:>6.1%}]"
                f"{f'{(b_ - a) * 100:.0f} pp':>10}")

    cab = f"{'':<14}{'estimativa':>8}{'MC (pp)':>10}   {f'bootstrap {NIVEL:.0%}':<20}{'largura':>10}"
    print(f"\nRebaixamento (Z4):\n{cab}")
    for t in TIMES_EM_FOCO:
        i = times.index(t)
        print(linha(t, principal.loc[t, "z4"], z4[:, i]))
    print(f"\nTítulo:\n{cab}")
    for t in ("Flamengo RJ", "Palmeiras"):
        i = times.index(t)
        print(linha(t, principal.loc[t, "titulo"], titulo[:, i]))
    print("\nMC (pp) = erro de Monte Carlo com 200 mil simulações (IC 95%, em pontos percentuais).")
    print("bootstrap = incerteza por a força dos times ser estimada com poucos jogos.")

    # Comparação par a par. Olhar se os intervalos de dois times se sobrepõem NÃO vale: os erros de
    # estimativa dos times são correlacionados (nas mesmas versões do bootstrap um sobe quando o outro
    # desce). O certo é olhar a diferença dentro de cada versão.
    foco = ["Gremio", "Corinthians", "Internacional", "Vitoria", "Mirassol"]
    print(f"\nDiferença de P(Z4) entre pares de times (em pontos percentuais; bootstrap {NIVEL:.0%}):")
    print(f"{'par':<32}{'estimativa':>11}{'intervalo':>20}{'P(dif > 0)':>12}")
    for a_i in range(len(foco)):
        for b_i in range(a_i + 1, len(foco)):
            i, j = times.index(foco[a_i]), times.index(foco[b_i])
            d = 100 * (z4[:, i] - z4[:, j])
            est = 100 * (principal.loc[foco[a_i], "z4"] - principal.loc[foco[b_i], "z4"])
            l, h = np.percentile(d, [lo, hi])
            print(f"{foco[a_i] + ' - ' + foco[b_i]:<32}{est:>+10.1f} [{l:>+7.1f} a {h:>+6.1f}]{(d > 0).mean():>11.0%}")
    print("P(dif > 0) = fração das versões do bootstrap em que o primeiro time tem mais risco que o segundo.")

    # grava os intervalos de todos os times para os gráficos (grafico_z4.py)
    dist = principal.attrs["distribuicao"].loc[times]
    pos_lo, pos_hi = np.percentile(posicoes, [lo, hi], axis=0)       # (time, posição)
    linhas = [{"time": t, "posicao": p + 1, "prob": dist.iloc[i, p],
               "ic_inf": pos_lo[i, p], "ic_hi": pos_hi[i, p]}
              for i, t in enumerate(times) for p in range(len(times))]
    pd.DataFrame(linhas).rename(columns={"ic_hi": "ic_sup"}).round(6).to_csv(ARQ_POSICOES_IC, index=False)

    z4_lo, z4_hi = np.percentile(z4, [lo, hi], axis=0)
    t_lo, t_hi = np.percentile(titulo, [lo, hi], axis=0)
    pd.DataFrame({
        "time": times, "z4": principal.loc[times, "z4"].to_numpy(), "z4_inf": z4_lo, "z4_sup": z4_hi,
        "titulo": principal.loc[times, "titulo"].to_numpy(), "titulo_inf": t_lo, "titulo_sup": t_hi,
    }).round(6).to_csv(ARQ_RESUMO_IC, index=False)
    (PASTA_DADOS / "metadados_bootstrap.json").write_text(json.dumps({
        "gerado_em": dt.datetime.now().isoformat(timespec="seconds"),
        "versoes": B, "simulacoes_por_versao": SIMS_POR_VERSAO, "nivel": NIVEL, "semente": SEMENTE_BOOT,
        "n_simulacoes_estimativa_principal": SIMS_PRINCIPAL, "jogos_na_base_de_forca": len(df),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nIntervalos salvos em {ARQ_POSICOES_IC.name} e {ARQ_RESUMO_IC.name}")


if __name__ == "__main__":
    main()
