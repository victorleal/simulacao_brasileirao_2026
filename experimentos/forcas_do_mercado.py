"""
Forças dos times implícitas nas odds de fechamento do mercado.

Em vez de estimar ataque e defesa pelos gols (atalho de razão), ajusta-se o mesmo modelo
(Poisson + Dixon-Coles: log lambda = h + a[mandante] + b[visitante], log mu = a[visitante] + b[mandante])
para que as probabilidades de vitória/empate/derrota que ele dá nos jogos JÁ DISPUTADOS fiquem o mais
próximo possível das do mercado (odds médias de fechamento, margem removida por normalização):

    perda = - soma_jogos peso * soma_{V,E,D} q_mercado * log p_modelo      (entropia cruzada)

O mercado já incorpora escalação, lesões, forma e motivação, que os resultados sozinhos não mostram.
O rho de Dixon-Coles é fixo (o das odds não o identifica). Só as odds de jogos JÁ DISPUTADOS entram no
ajuste; as odds do jogo que está sendo previsto nunca são usadas (elas são o benchmark).

Este script:
  1. backtest walk-forward (refit semanal, 2019-2026) comparando o atalho atual com o ajuste pelo mercado
     (e com o próprio mercado como teto de referência);
  2. ajuste final com os dados de hoje e simulação dos 42 jogos restantes lado a lado com o modelo atual.

Como rodar:
    python experimentos/forcas_do_mercado.py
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
from temporadas_anteriores import JOGOS_FICTICIOS, forcas

TEMPORADA_ATUAL = 2026
PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"
ARQ_CACHE = PASTA_DADOS / "BRA_football_data.csv"
ARQ_FORCAS_MERCADO = PASTA_DADOS / "forcas_times_mercado.csv"
ARQ_DIST_MODELOS = PASTA_DADOS / "distribuicao_posicoes_modelos.csv"   # lido por grafico_z4.py
ARQ_FORCAS_MODELOS = PASTA_DADOS / "forcas_times_modelos.csv"          # lido por grafico_proximo_jogo.py
ARQ_META_MODELOS = PASTA_DADOS / "metadados_modelos.json"              # ficha da rodada, mostrada nos gráficos

# modelos da simulação final: (id, nome exibido, descrição)
MODELOS_FINAIS = [
    ("atalho", "Modelo principal", "força pelos gols (gols ÷ média da liga), 2026 + 3 temporadas anteriores (peso 0,5^k)"),
    ("mercado_3temp", "Mercado, 3 temporadas",
     "força ajustada às odds de fechamento dos jogos já disputados, 2026 + 3 temporadas anteriores (peso 0,5^k)"),
    ("mercado_2026", "Mercado, só 2026", "força ajustada às odds de fechamento, só a temporada atual"),
    ("mercado_idade", "Mercado, decaimento 120 d",
     "força ajustada às odds de fechamento, peso pela idade do jogo (meia-vida de 120 dias)"),
]
with open(PASTA_DADOS / "parametros_modelo.csv", encoding="utf-8") as _f:
    RHO = float(next(csv.DictReader(_f))["rho"])

TEMPORADAS_TESTE = range(2019, 2027)
K_PASSADO, PESO = 3, 0.5          # como no modelo final
MEIA_VIDA_DIAS = 120              # variante com decaimento por idade do jogo
DIAS_JANELA = 7                   # o ajuste é refeito uma vez por semana no backtest

G = m.MAX_GOLS
KS = np.arange(G + 1)
MASCARAS = np.zeros((3, G + 1, G + 1))   # 0 = vitória do mandante, 1 = empate, 2 = vitória do visitante
for _x in range(G + 1):
    for _y in range(G + 1):
        MASCARAS[0 if _x > _y else 1 if _x == _y else 2, _x, _y] = 1.0


# ----------------------------------------------------------------------
# DADOS
# ----------------------------------------------------------------------
def carregar(complemento=False):
    """Jogos com as probabilidades do mercado (odds médias de fechamento, margem removida).

    Com `complemento=True`, acrescenta os jogos já encerrados no ESPN que o football-data ainda não trouxe
    (sem odds: probabilidades NaN). Servem para a tabela atual e para as forças pelos gols, nunca para o
    ajuste às odds."""
    bruto = pd.read_csv(ARQ_CACHE) if ARQ_CACHE.exists() else pd.read_csv(m.URL_DADOS)
    j = bruto[(bruto["League"] == "Serie A") & bruto["HG"].notna() & bruto["AvgCH"].notna()]
    df = pd.DataFrame({
        "temporada": j["Season"].astype(int),
        "data": pd.to_datetime(j["Date"], format="%d/%m/%Y"),
        "mandante": j["Home"], "visitante": j["Away"],
        "gols_mandante": j["HG"].astype(int), "gols_visitante": j["AG"].astype(int),
    })
    inv = 1.0 / j[["AvgCH", "AvgCD", "AvgCA"]].to_numpy()
    q = inv / inv.sum(axis=1, keepdims=True)          # normaliza: tira a margem da casa
    df[["q_v", "q_e", "q_d"]] = q
    if complemento:
        atual = df[df["temporada"] == TEMPORADA_ATUAL]
        extras = complemento_espn.jogos_faltantes(set(zip(atual["mandante"], atual["visitante"])))
        if extras:
            df = pd.concat([df, pd.DataFrame({
                "temporada": TEMPORADA_ATUAL,
                "data": [pd.Timestamp(j["data"]).normalize() for j in extras],
                "mandante": [j["mandante"] for j in extras], "visitante": [j["visitante"] for j in extras],
                "gols_mandante": [j["gols_mandante"] for j in extras],
                "gols_visitante": [j["gols_visitante"] for j in extras],
                "q_v": np.nan, "q_e": np.nan, "q_d": np.nan})], ignore_index=True)
    return df.sort_values(["temporada", "data"], kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------
# AJUSTE PELO MERCADO
# ----------------------------------------------------------------------
def perda_e_gradiente(theta, N, c, f, q, w, rho):
    """Entropia cruzada média ponderada entre as odds e o modelo, e seu gradiente (analítico)."""
    a, b, h = theta[:N], theta[N:2 * N], theta[2 * N]
    with np.errstate(over="ignore", invalid="ignore"):
        lam, mu = np.exp(h + a[c] + b[f]), np.exp(a[f] + b[c])
        if not (np.isfinite(lam).all() and np.isfinite(mu).all() and lam.max() < 50 and mu.max() < 50):
            return np.inf, np.zeros_like(theta)
    pl = np.exp(-lam)[:, None] * lam[:, None] ** KS / m.fatorial
    pm = np.exp(-mu)[:, None] * mu[:, None] ** KS / m.fatorial
    dl, dm = pl * (KS - lam[:, None]), pm * (KS - mu[:, None])     # derivadas em relação a log(lambda), log(mu)
    PP = pl[:, :, None] * pm[:, None, :]
    T = np.ones_like(PP)                                           # fator de Dixon-Coles
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = 1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, 1 - rho
    P = T * PP
    dPl, dPm = T * dl[:, :, None] * pm[:, None, :], T * pl[:, :, None] * dm[:, None, :]
    dPl[:, 0, 0] -= lam * mu * rho * PP[:, 0, 0]
    dPm[:, 0, 0] -= lam * mu * rho * PP[:, 0, 0]
    dPl[:, 0, 1] += lam * rho * PP[:, 0, 1]
    dPm[:, 1, 0] += mu * rho * PP[:, 1, 0]

    p = np.maximum(np.einsum("nxy,oxy->no", P, MASCARAS), 1e-12)   # (n, 3): P(V), P(E), P(D)
    dpl, dpm = np.einsum("nxy,oxy->no", dPl, MASCARAS), np.einsum("nxy,oxy->no", dPm, MASCARAS)
    W = w.sum()
    perda = -(w[:, None] * q * np.log(p)).sum() / W
    coef = -(w[:, None] * q / p) / W
    g_lam, g_mu = (coef * dpl).sum(axis=1), (coef * dpm).sum(axis=1)
    grad = np.zeros_like(theta)
    grad[:N] = np.bincount(c, g_lam, N) + np.bincount(f, g_mu, N)
    grad[N:2 * N] = np.bincount(f, g_lam, N) + np.bincount(c, g_mu, N)
    grad[2 * N] = g_lam.sum()
    return perda, grad


def ajustar_mercado(N, c, f, q, w, rho=RHO, theta0=None):
    """Ajusta a, b (por clube) e h (mando) às probabilidades do mercado. Devolve theta."""
    if theta0 is None:
        theta0 = np.zeros(2 * N + 1)
        theta0[:N] = np.log(1.1)
        theta0[2 * N] = np.log(1.4 / 1.1)
    theta, _ = m.bfgs(lambda th: perda_e_gradiente(th, N, c, f, q, w, rho), theta0, max_iter=150, tol=1e-6)
    return theta


def lambdas_theta(theta, N, c, f):
    a, b, h = theta[:N], theta[N:2 * N], theta[2 * N]
    return np.exp(h + a[c] + b[f]), np.exp(a[f] + b[c])


# ----------------------------------------------------------------------
# PESOS DE CADA VARIANTE
# ----------------------------------------------------------------------
def pesos(variante, df, idx, s, d0):
    """Pesos dos jogos de treino `idx` para prever a partir da data d0, na temporada s."""
    temp = df["temporada"].to_numpy()[idx]
    if variante == "atual":                                    # só a temporada em curso
        return (temp == s).astype(float)
    if variante == "idade":                                    # decaimento pela idade do jogo
        idade = (d0 - df["data"].to_numpy()[idx]) / np.timedelta64(1, "D")
        return 0.5 ** (idade / MEIA_VIDA_DIAS)
    return PESO ** (s - temp).astype(float)                    # "temporadas": 1, 0,5, 0,25, 0,125


# ----------------------------------------------------------------------
# BACKTEST
# ----------------------------------------------------------------------
def notas_mercado(q, x, y):
    """log-score de V/E/D e RPS do próprio mercado."""
    real = 0 if x > y else 1 if x == y else 2
    obs = np.cumsum(np.eye(3)[real])[:2]
    return np.log(q[real]), 0.5 * ((np.cumsum(q)[:2] - obs) ** 2).sum()


def backtest(df, N, c, f, x, y, clubes_idx):
    modelos = ["atalho (modelo atual)", "mercado, 3 temporadas", "mercado, só temporada atual",
               "mercado, decaimento 120 d"]
    var_de = {modelos[1]: "temporadas", modelos[2]: "atual", modelos[3]: "idade"}
    notas = {mdl: [] for mdl in modelos}
    notas["mercado (benchmark)"] = []
    meta = []        # (temporada, posição do jogo na temporada)
    temp = df["temporada"].to_numpy()
    datas = df["data"].to_numpy()
    q = df[["q_v", "q_e", "q_d"]].to_numpy()
    inicio = time.time()

    for s in TEMPORADAS_TESTE:
        idx_s = np.where(temp == s)[0]
        datas_s = datas[idx_s]
        corte_data = datas_s[m.JOGOS_MINIMOS_BACKTEST]
        janela = ((datas_s - corte_data) / np.timedelta64(1, "D") // DIAS_JANELA).astype(int)
        thetas = {v: None for v in var_de.values()}
        for jn in np.unique(janela[datas_s >= corte_data]):
            te_pos = np.where((janela == jn) & (datas_s >= corte_data))[0]
            te = idx_s[te_pos]
            d0 = datas[te].min()
            tr = np.where((temp >= s - K_PASSADO) & (temp <= s) & (datas < d0))[0]
            if len(tr) < 100:
                continue

            # atalho: razão gols / média, pesos de temporada
            w_a = pesos("temporadas", df, tr, s, d0)
            at, de, mc, mf = forcas(N, c[tr], f[tr], x[tr], y[tr], w_a)
            lam_a, mu_a = at[c[te]] * de[f[te]] * mc, at[f[te]] * de[c[te]] * mf
            P_a = m.tabela_placares(lam_a, mu_a, RHO)

            P_m = {}
            for mdl, var in var_de.items():
                w_ = pesos(var, df, tr, s, d0)
                keep = w_ > 1e-6
                thetas[var] = ajustar_mercado(N, c[tr][keep], f[tr][keep], q[tr][keep], w_[keep], RHO, thetas[var])
                lam, mu = lambdas_theta(thetas[var], N, c[te], f[te])
                P_m[mdl] = m.tabela_placares(lam, mu, RHO)

            for j, i in enumerate(te):
                notas[modelos[0]].append(m.notas_do_jogo(P_a[j], x[i], y[i]))
                for mdl in var_de:
                    notas[mdl].append(m.notas_do_jogo(P_m[mdl][j], x[i], y[i]))
                lv, rp = notas_mercado(q[i], x[i], y[i])
                notas["mercado (benchmark)"].append((np.nan, lv, rp))
                meta.append((s, int(te_pos[j])))   # posição do jogo dentro da temporada (0 a 379)
        print(f"  {s} ok ({time.time() - inicio:.0f}s)", flush=True)

    return {k: np.array(v) for k, v in notas.items()}, np.array(meta), modelos


def relatorio(notas, meta, modelos, filtro, titulo):
    ref = notas[modelos[0]][filtro]
    n = int(filtro.sum())
    print(f"\n{titulo} ({n} jogos)")
    print("log V/E/D: maior = melhor | RPS: menor = melhor | dif. = vs. atalho (modelo atual), ± erro padrão\n")
    print(f"{'modelo':<30}{'log-placar':>11}{'log V/E/D':>11}{'RPS':>8}{'dif. log V/E/D':>18}{'dif. RPS':>17}")
    for nome, v in notas.items():
        v = v[filtro]
        if nome == modelos[0]:
            d1 = d2 = "-"
        else:
            a_, b_ = v[:, 1] - ref[:, 1], v[:, 2] - ref[:, 2]
            d1 = f"{a_.mean():+.4f} ± {a_.std(ddof=1) / np.sqrt(n):.4f}"
            d2 = f"{b_.mean():+.4f} ± {b_.std(ddof=1) / np.sqrt(n):.4f}"
        lp = "-" if np.isnan(v[:, 0]).any() else f"{v[:, 0].mean():.4f}"
        print(f"{nome:<30}{lp:>11}{v[:, 1].mean():>11.4f}{v[:, 2].mean():>8.4f}{d1:>18}{d2:>17}")


# ----------------------------------------------------------------------
# AJUSTE FINAL E SIMULAÇÃO
# ----------------------------------------------------------------------
def simulacao_final(df, N, c, f, x, y, clubes, idx_clube, n_sims):
    s = 2026
    temp = df["temporada"].to_numpy()
    tr = np.where((temp >= s - K_PASSADO) & (temp <= s))[0]
    atual = np.where(temp == s)[0]
    jogos = df.loc[atual, ["mandante", "visitante", "gols_mandante", "gols_visitante"]].reset_index(drop=True)
    times = sorted(set(jogos["mandante"]) | set(jogos["visitante"]))
    indice = {t: i for i, t in enumerate(times)}
    ids = [idx_clube[t] for t in times]
    d0 = df["data"].to_numpy()[atual].max() + np.timedelta64(1, "D")
    q = df[["q_v", "q_e", "q_d"]].to_numpy()
    m.N_SIMULACOES = n_sims

    # parâmetros de cada modelo na forma lambda = exp(h + a[casa] + b[fora]), mu = exp(a[fora] + b[casa])
    parametros = {}
    w_a = pesos("temporadas", df, tr, s, d0)
    at, de, mc, mf = forcas(N, c[tr], f[tr], x[tr], y[tr], w_a, JOGOS_FICTICIOS)   # igual ao modelo final
    parametros["atalho"] = (np.log(at[ids] * mf), np.log(de[ids]), np.log(mc / mf))
    for id_, var in (("mercado_3temp", "temporadas"), ("mercado_2026", "atual"), ("mercado_idade", "idade")):
        w_ = pesos(var, df, tr, s, d0)
        keep = (w_ > 1e-6) & np.isfinite(q[tr][:, 0])           # jogos complementados não têm odds
        th = ajustar_mercado(N, c[tr][keep], f[tr][keep], q[tr][keep], w_[keep], RHO)
        parametros[id_] = (th[:N][ids], th[N:2 * N][ids], th[2 * N])

    res = {id_: m.simular(jogos, times, indice, a, b, h, RHO, imprimir=False) for id_, (a, b, h) in parametros.items()}
    nome_de = {id_: nome for id_, nome, _ in MODELOS_FINAIS}

    # --- grava tudo o que os gráficos precisam: distribuições, forças e a ficha da rodada ---
    pd.DataFrame([(id_, t, int(p), res[id_].attrs["distribuicao"].loc[t, p])
                  for id_, _, _ in MODELOS_FINAIS for t in times for p in res[id_].attrs["distribuicao"].columns],
                 columns=["modelo", "time", "posicao", "prob"]).round(6).to_csv(ARQ_DIST_MODELOS, index=False)
    pd.DataFrame([(id_, t, parametros[id_][0][i], parametros[id_][1][i], parametros[id_][2])
                  for id_, _, _ in MODELOS_FINAIS for i, t in enumerate(times)],
                 columns=["modelo", "time", "a", "b", "h"]).round(8).to_csv(ARQ_FORCAS_MODELOS, index=False)
    th3 = parametros["mercado_3temp"]
    pd.DataFrame({"ataque": np.exp(th3[0]), "defesa": np.exp(th3[1])}, index=times).round(6).to_csv(ARQ_FORCAS_MERCADO)
    ultimo_jogo = pd.Timestamp(df["data"].to_numpy()[atual].max())
    n_restantes = len(times) * (len(times) - 1) - len(jogos)
    ARQ_META_MODELOS.write_text(json.dumps({
        "gerado_em": dt.datetime.now().isoformat(timespec="seconds"),
        "n_simulacoes": n_sims, "semente": m.SEMENTE, "tamanho_lote": m.TAMANHO_LOTE,
        "dados_ate": f"{ultimo_jogo:%d/%m/%Y}", "jogos_realizados": len(jogos), "jogos_restantes": n_restantes,
        "rho": RHO, "temporada": s,
        "jogos_complementados": [
            {"mandante": r.mandante, "visitante": r.visitante, "gols_mandante": int(r.gols_mandante),
             "gols_visitante": int(r.gols_visitante), "data": f"{r.data:%d/%m/%Y}"}
            for r in df.loc[atual].itertuples() if np.isnan(r.q_v)],
        "modelos": [{"id": i, "nome": n, "descricao": d} for i, n, d in MODELOS_FINAIS],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Distribuições de {len(MODELOS_FINAIS)} modelos ({n_sims:,} simulações cada) salvas em {ARQ_DIST_MODELOS.name}")

    nomes = [i for i, _, _ in MODELOS_FINAIS]
    foco = ["Gremio", "Corinthians", "Internacional", "Vitoria", "Mirassol", "Coritiba", "Vasco", "Botafogo RJ"]
    print(f"\nProbabilidade de Z4 em 2026 ({n_sims:,} simulações por modelo):")
    print(f"{'':<16}{'pts':>4}" + "".join(f"{nome_de[n]:>27}" for n in nomes))
    for t in foco:
        print(f"{t:<16}{int(res[nomes[0]].loc[t, 'pts_hoje']):>4}" + "".join(f"{res[n].loc[t, 'z4']:>27.1%}" for n in nomes))
    print("\nTítulo:")
    for t in ("Flamengo RJ", "Palmeiras"):
        print(f"{t:<16}{int(res[nomes[0]].loc[t, 'pts_hoje']):>4}" + "".join(f"{res[n].loc[t, 'titulo']:>27.1%}" for n in nomes))


def main():
    df = carregar()
    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    idx_clube = {t: i for i, t in enumerate(clubes)}
    N = len(clubes)
    c = df["mandante"].map(idx_clube).to_numpy()
    f = df["visitante"].map(idx_clube).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    print(f"{len(df)} jogos com odds, {df['temporada'].min()}-{df['temporada'].max()}; rho fixo = {RHO:.3f}\n")

    n_sims = 200_000
    if "--simulacoes" in sys.argv:                 # ex.: --simulacoes 1000000
        n_sims = int(sys.argv[sys.argv.index("--simulacoes") + 1])

    if "--sem-backtest" not in sys.argv:           # o backtest leva ~3 min; --sem-backtest roda só a simulação
        print("Backtest walk-forward (refit semanal):")
        notas, meta, modelos = backtest(df, N, c, f, x, y, idx_clube)
        todos = np.ones(len(meta), dtype=bool)
        relatorio(notas, meta, modelos, todos, f"TODOS os jogos de teste, {TEMPORADAS_TESTE[0]}-{TEMPORADAS_TESTE[-1]}")
        relatorio(notas, meta, modelos, meta[:, 1] >= 340, "Só as últimas 4 rodadas de cada temporada (jogo 341 em diante)")
        relatorio(notas, meta, modelos, meta[:, 0] == 2026, "Só 2026")

    # A rodada final inclui os jogos já encerrados que o football-data ainda não trouxe (tabela e forças pelos gols).
    df = carregar(complemento=True)
    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    idx_clube = {t: i for i, t in enumerate(clubes)}
    N = len(clubes)
    c = df["mandante"].map(idx_clube).to_numpy()
    f = df["visitante"].map(idx_clube).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    simulacao_final(df, N, c, f, x, y, clubes, idx_clube, n_sims)


if __name__ == "__main__":
    main()
