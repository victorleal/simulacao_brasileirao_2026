"""
Consolida a grade de simulações (dados/grade_simulacoes/z4_N*_s*.csv, gerados por grade_simulacoes.py).

1. ERRO DE MONTE CARLO POR N: em cada tamanho (200 mil a 2,5 milhões), com várias sementes independentes:
     - desvio padrão entre sementes do Z4 e do título de cada time (quanto a estimativa "balança");
     - erro médio absoluto contra uma referência = média de TODAS as outras execuções (a execução avaliada fica de fora);
     - comparação com a teoria: erro médio = 0,80 x raiz(p (1 - p) / N).
2. "MELHORA EM RELAÇÃO À REALIDADE DE 2026?": para cada jogo de 2026 já disputado, a previsão é feita ANTES do jogo (só com
   dados anteriores) e transformada em N placares sorteados (multinomial), como a página de verificação. Com as
   frequências simuladas de vitória/empate/derrota, mede-se log-loss, Brier, RPS e acerto do resultado mais provável contra
   o resultado real, para cada N e cada semente, e compara-se com o cálculo exato (N infinito).

Como rodar:
    python experimentos/analisar_grade.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experimentos"))

import ajuste_mle_backtest as m        # noqa: E402
from grafico_verificacao import TEMPORADA, carregar_jogos, previsoes_as_cegas   # noqa: E402

PASTA = RAIZ / "dados" / "grade_simulacoes"
FOCO = ["Gremio", "Corinthians", "Vitoria", "Internacional", "Mirassol"]


def parte1():
    arquivos = sorted(PASTA.glob("z4_N*_s*.csv"))
    if not arquivos:
        raise SystemExit("Sem arquivos em dados/grade_simulacoes: rode grade_simulacoes.py antes.")
    tabela = pd.concat([pd.read_csv(a) for a in arquivos], ignore_index=True)
    times = sorted(tabela["time"].unique())
    execs = tabela.groupby(["n_simulacoes", "semente"])
    chaves = list(execs.groups)
    z4 = np.array([execs.get_group(k).set_index("time").loc[times, "z4"].to_numpy() for k in chaves])
    tit = np.array([execs.get_group(k).set_index("time").loc[times, "titulo"].to_numpy() for k in chaves])
    ns = np.array([k[0] for k in chaves], dtype=float)
    seg = np.array([execs.get_group(k)["segundos"].iloc[0] for k in chaves])
    total = ns.sum()

    def referencia(valores):
        s = (valores * ns[:, None]).sum(axis=0)
        return (s[None, :] - valores * ns[:, None]) / (total - ns)[:, None]       # sem a própria execução

    ref_z4, ref_tit = referencia(z4), referencia(tit)
    pooled_z4 = (z4 * ns[:, None]).sum(axis=0) / total
    pooled_tit = (tit * ns[:, None]).sum(axis=0) / total
    em_jogo = [i for i, t in enumerate(times) if 0.005 < pooled_z4[i] < 0.995]
    foco = [times.index(t) for t in FOCO]
    flam = times.index("Flamengo RJ")
    print(f"{len(chaves)} execuções ({int(total):,} simulações no total); referência de cada execução = média das outras".replace(",", "."))
    print(f"times em disputa pelo Z4 (0,5% < Z4 < 99,5%): {', '.join(times[i] for i in em_jogo)}\n")
    cab = (f"{'N':>10}{'exec.':>7}{'s/exec.':>9}{'dp Z4 (foco)':>14}{'teoria':>8}{'erro médio Z4 (foco)':>22}"
           f"{'erro médio Z4 (disputa)':>25}{'erro máx. Z4':>14}{'dp título Flamengo':>20}{'teoria':>8}{'erro título':>13}")
    print(cab)
    linhas = []
    for n in sorted(set(ns)):
        mk = ns == n
        dp = lambda v, idx: float(np.mean([v[mk][:, i].std(ddof=1) for i in idx])) * 100
        teoria = lambda p, idx: float(np.mean([math.sqrt(p[i] * (1 - p[i]) / n) for i in idx])) * 100
        err = lambda v, r, idx: float(np.abs(v[mk][:, idx] - r[mk][:, idx]).mean()) * 100
        erro_max = float(np.abs(z4[mk] - ref_z4[mk]).max()) * 100
        linha = (int(n), int(mk.sum()), float(seg[mk].mean()), dp(z4, foco), teoria(pooled_z4, foco), err(z4, ref_z4, foco),
                 err(z4, ref_z4, em_jogo), erro_max, dp(tit, [flam]), teoria(pooled_tit, [flam]), err(tit, ref_tit, [flam]))
        linhas.append(linha)
        print(f"{int(n):>10,}{int(mk.sum()):>7}{seg[mk].mean():>9.1f}{linha[3]:>14.3f}{linha[4]:>8.3f}{linha[5]:>22.3f}"
              f"{linha[6]:>25.3f}{linha[7]:>14.3f}{linha[8]:>20.3f}{linha[9]:>8.3f}{linha[10]:>13.3f}".replace(",", "."))
    print("(erros em pontos percentuais; 'dp' = desvio padrão entre sementes; 'teoria' = raiz(p(1-p)/N))")
    pd.DataFrame(linhas, columns=["N", "execucoes", "segundos", "dp_z4_foco", "teoria_z4_foco", "erro_medio_z4_foco", "erro_medio_z4_disputa",
                                  "erro_max_z4", "dp_titulo_flamengo", "teoria_titulo", "erro_titulo"]).round(4).to_csv(
        PASTA.parent / "grade_simulacoes_resumo.csv", index=False)
    return sorted(set(ns)), sorted(set(int(k[1]) for k in chaves))


def parte2(tamanhos, sementes):
    df, _ = carregar_jogos()
    lam, mu = previsoes_as_cegas(df)
    idx = np.where(df["temporada"].to_numpy() == TEMPORADA)[0]
    x, y = df["gols_mandante"].to_numpy()[idx], df["gols_visitante"].to_numpy()[idx]
    P = m.tabela_placares(lam[idx], mu[idx], 0.0)
    n_j = len(idx)
    real = np.where(x > y, 0, np.where(x == y, 1, 2))
    I = np.arange(P.shape[1])[:, None]
    J = np.arange(P.shape[2])[None, :]
    mascaras = [(I > J), (I == J), (I < J)]
    exato = np.stack([(P * mk[None]).sum(axis=(1, 2)) for mk in mascaras], axis=1)

    def metricas(p):
        p = np.clip(p, 1e-12, 1)
        ll = np.log(p[np.arange(n_j), real]).mean()
        obs = np.eye(3)[real]
        brier = ((p - obs) ** 2).sum(axis=1).mean()
        rps = (0.5 * ((np.cumsum(p, axis=1)[:, :2] - np.cumsum(obs, axis=1)[:, :2]) ** 2).sum(axis=1)).mean()
        acerto = float((p.argmax(axis=1) == real).mean())
        return ll, brier, rps, acerto

    ex = metricas(exato)
    print(f"\nPREVISÕES CONTRA A REALIDADE DE 2026 ({n_j} jogos já disputados, cada um previsto sem ver o resultado)")
    print(f"exato (N infinito): log-loss {ex[0]:.5f} | Brier {ex[1]:.5f} | RPS {ex[2]:.5f} | acerto V/E/D {ex[3]:.1%}\n")
    print(f"{'N':>10}{'log-loss (dif. p/ exato)':>28}{'Brier (dif.)':>16}{'RPS (dif.)':>14}{'acerto V/E/D':>15}{'dp do acerto':>14}{'jogos c/ resultado mais provável trocado':>42}")
    p_flat = P.reshape(n_j, -1)
    for n in tamanhos:
        ms, trocas = [], []
        for s in sementes:
            rng = np.random.default_rng(1000 + s)
            freq = np.empty((n_j, 3))
            for g in range(n_j):
                cont = rng.multinomial(int(n), p_flat[g] / p_flat[g].sum()).reshape(P.shape[1], P.shape[2])
                freq[g] = [cont[mk].sum() for mk in mascaras]
            freq /= n
            ms.append(metricas(freq))
            trocas.append(int((freq.argmax(axis=1) != exato.argmax(axis=1)).sum()))
        ms = np.array(ms)
        print(f"{int(n):>10,}{ms[:, 0].mean() - ex[0]:>+28.7f}{ms[:, 1].mean() - ex[1]:>+16.7f}{ms[:, 2].mean() - ex[2]:>+14.7f}"
              f"{ms[:, 3].mean():>15.2%}{ms[:, 3].std(ddof=1):>14.3%}{np.mean(trocas):>42.2f}".replace(",", "."))
    print("(dif. = média das sementes menos o valor exato; log-loss: + = melhor, Brier e RPS: − = melhor)")


def main():
    tamanhos, sementes = parte1()
    parte2(tamanhos, sementes)


if __name__ == "__main__":
    main()
