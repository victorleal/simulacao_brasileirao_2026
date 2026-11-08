"""
Teste de teto da escalação: saber QUEM JOGOU (escalação real do jogo) melhora a previsão do placar?

É um teste "de oráculo": usa a escalação que de fato entrou em campo, que só se conhece perto do início do jogo.
Se nem assim houver ganho, a escalação não vale a pena. Se houver, o ganho é um teto do que se conseguiria com
lesões/escalações previstas.

DADOS: dados/escalacoes_espn.csv (coletar_escalacoes_espn.py): titulares e estatísticas por jogador, jogos de 2022 a 2026.

VARIÁVEIS de cada time em cada jogo (só com os jogos anteriores do próprio time, últimas 10 partidas; pelo menos 5):
    cont     fração dos 11 titulares de hoje que estão entre os 11 jogadores com mais jogos como titular nas últimas 10
             partidas (1,00 = o time de sempre; mede rodízio e desfalques)
    gk_ok    1 se o goleiro titular é o goleiro mais usado nas últimas 10 partidas, senão 0
    dofe     força ofensiva do time de hoje menos a média dos times que o time vinha usando: cada jogador vale
             (gols + 0,5 x assistências) por jogo disputado nas últimas 20 partidas do time (encolhido para a média da liga
             com 5 jogos fictícios); a força do time é a soma dos 11 titulares. Negativo = faltam jogadores que fazem gols.

MODELO (como em moral_do_time.py):
    log(lambda_mandante) = log(lambda_base) + gama x z_mandante + delta x z_visitante     (idem para o visitante)
    gama = efeito da variável do próprio time nos gols que ele faz; delta = efeito da variável do adversário.
  BASE = modelo atual (ataque/defesa com 10 jogos fictícios, 3 temporadas anteriores com peso 0,5^k, rho = 0).
  gama e delta por máxima verossimilhança de Poisson, re-estimados a cada data só com jogos anteriores.

AVALIAÇÃO: jogos a partir do 100º de cada temporada, 2023-2026 (o treino começa em 2022); diferença pareada vs. base em
log-placar, log V/E/D e RPS ± erro padrão por jogo [agrupado por temporada].

Como rodar:
    python experimentos/escalacao_oraculo.py
"""

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import moral_do_time as mt             # noqa: E402
import complemento_espn                # noqa: E402
from ajuste_encolhido import ajustar, notas0   # noqa: E402

ARQ = RAIZ / "dados" / "escalacoes_espn.csv"
JOGOS_HIST = 10
MIN_HIST = 5
JANELA_OFENSIVA = 20
FICTICIOS_OFENSIVO = 5
TAU = 10
VARS = ["cont", "gk_ok", "dofe"]
MIN_TREINO = 300


def carregar_df():
    df = mt.carregar()
    t26 = df[df["temporada"] == 2026]
    extra = complemento_espn.jogos_faltantes(set(zip(t26["mandante"], t26["visitante"])))
    if extra:
        df = pd.concat([df, pd.DataFrame({
            "temporada": 2026, "data": [pd.Timestamp(f"{j['data']:%Y-%m-%d}") for j in extra],
            "mandante": [j["mandante"] for j in extra], "visitante": [j["visitante"] for j in extra],
            "gols_mandante": [j["gols_mandante"] for j in extra], "gols_visitante": [j["gols_visitante"] for j in extra],
            "oddH": np.nan, "oddD": np.nan, "oddA": np.nan})], ignore_index=True)
        df = df.sort_values(["temporada", "data"], kind="stable").reset_index(drop=True)
    return df


def variaveis_de_escalacao():
    """{(temporada, mandante, visitante): {'home': [cont, gk_ok, dofe], 'away': [...]}} com histórico anterior."""
    e = pd.read_csv(ARQ, dtype={"evento": str, "atleta_id": str})
    e["data"] = pd.to_datetime(e["data"].str.replace("Z", "", regex=False))
    e["temporada"] = e["data"].dt.year
    jogos = (e.groupby("evento").agg(data=("data", "first"), temporada=("temporada", "first"), mandante=("mandante", "first"),
                                      visitante=("visitante", "first")).sort_values("data"))
    por_jogo_time = {}
    for (ev, time), g in e.groupby(["evento", "time"]):
        por_jogo_time[(ev, time)] = g
    taxa_liga = (e["gols"].sum() + 0.5 * e["assistencias"].sum()) / max(1, ((e["titular"] + e["entrou"]) > 0).sum())

    historico = defaultdict(list)            # time -> lista de DataFrames (jogos anteriores do time, em ordem)
    saida = {}
    for ev, j in jogos.iterrows():
        feats = {}
        for lado, time in (("home", j["mandante"]), ("away", j["visitante"])):
            g = por_jogo_time.get((ev, time))
            if g is None:
                continue
            hist = historico[time][-JOGOS_HIST:]
            if len(hist) >= MIN_HIST:
                tit_hoje = g[g["titular"] == 1]
                ids_hoje = set(tit_hoje["atleta_id"])
                # onze de sempre = 11 com mais jogos como titular nas últimas partidas
                contagem = defaultdict(int)
                for h in hist:
                    for a in h.loc[h["titular"] == 1, "atleta_id"]:
                        contagem[a] += 1
                habitual = {a for a, _ in sorted(contagem.items(), key=lambda kv: -kv[1])[:11]}
                cont = len(ids_hoje & habitual) / 11
                # goleiro
                goleiros = defaultdict(int)
                for h in hist:
                    for a in h.loc[(h["titular"] == 1) & (h["posicao"] == "G"), "atleta_id"]:
                        goleiros[a] += 1
                gk_hoje = set(tit_hoje.loc[tit_hoje["posicao"] == "G", "atleta_id"])
                gk_ok = 1.0 if goleiros and gk_hoje and max(goleiros, key=goleiros.get) in gk_hoje else 0.0
                # ofensivo: taxa de cada jogador nas últimas JANELA_OFENSIVA partidas do time
                gols, apar = defaultdict(float), defaultdict(int)
                for h in historico[time][-JANELA_OFENSIVA:]:
                    for a, gl, asst, t_, en in zip(h["atleta_id"], h["gols"], h["assistencias"], h["titular"], h["entrou"]):
                        if t_ or en:
                            gols[a] += gl + 0.5 * asst
                            apar[a] += 1
                taxa = lambda a: (gols[a] + FICTICIOS_OFENSIVO * taxa_liga) / (apar[a] + FICTICIOS_OFENSIVO)
                ofe_hoje = sum(taxa(a) for a in ids_hoje)
                ofe_hist = np.mean([sum(taxa(a) for a in h.loc[h["titular"] == 1, "atleta_id"]) for h in hist])
                feats[lado] = [cont, gk_ok, ofe_hoje - ofe_hist]
            historico[time].append(g)
        if len(feats) == 2:
            saida[(int(j["temporada"]), j["mandante"], j["visitante"])] = feats
    return saida


def main():
    if not ARQ.exists():
        raise SystemExit("Rode coletar_escalacoes_espn.py antes.")
    df = carregar_df()
    feats = variaveis_de_escalacao()
    n = len(df)
    chaves = list(zip(df["temporada"], df["mandante"], df["visitante"]))
    ZH, ZA = np.full((n, len(VARS)), np.nan), np.full((n, len(VARS)), np.nan)
    for i, k in enumerate(chaves):
        if k in feats:
            ZH[i], ZA[i] = feats[k]["home"], feats[k]["away"]
    tem = np.isfinite(ZH).all(axis=1) & np.isfinite(ZA).all(axis=1)
    print(f"{n} jogos no banco; {int(tem.sum())} com escalação e histórico suficiente (2022-2026)")
    todos = np.vstack([ZH[tem], ZA[tem]])
    mu_z, sd_z = todos.mean(axis=0), todos.std(axis=0)
    for k, v in enumerate(VARS):
        print(f"  {v:<7} média {mu_z[k]:.3f}  desvio padrão {sd_z[k]:.3f}")
    ZH, ZA = (ZH - mu_z) / sd_z, (ZA - mu_z) / sd_z
    ZH[~tem], ZA[~tem] = 0, 0

    clubes = sorted(set(df["mandante"]) | set(df["visitante"]))
    T = len(clubes)
    indice = {t: i for i, t in enumerate(clubes)}
    c = df["mandante"].map(indice).to_numpy()
    f = df["visitante"].map(indice).to_numpy()
    x, y = df["gols_mandante"].to_numpy(), df["gols_visitante"].to_numpy()
    temporada, data = df["temporada"].to_numpy(), df["data"].to_numpy()
    por_temp = {s: np.where(temporada == s)[0] for s in np.unique(temporada)}
    pos = np.zeros(n, dtype=int)
    for s, idx in por_temp.items():
        for d in np.unique(data[idx]):
            pos[idx[data[idx] == d]] = (data[idx] < d).sum()

    # base (modelo atual) para todos os jogos de 2022 em diante
    lam, mu = np.full(n, np.nan), np.full(n, np.nan)
    for s in range(2022, temporada.max() + 1):
        for d in np.unique(data[por_temp[s]]):
            te = por_temp[s][data[por_temp[s]] == d]
            atual = por_temp[s][data[por_temp[s]] < d]
            idx, pesos = [atual], [np.ones(len(atual))]
            for k in range(1, 4):
                if s - k in por_temp:
                    idx.append(por_temp[s - k])
                    pesos.append(np.full(len(por_temp[s - k]), 0.5 ** k))
            ii, ww = np.concatenate(idx), np.concatenate(pesos)
            a, dd, hc, hf = ajustar("razao", TAU, c[ii], f[ii], x[ii], y[ii], ww, T)
            lam[te], mu[te] = a[c[te]] * dd[f[te]] * hc, a[f[te]] * dd[c[te]] * hf

    o = np.concatenate([np.log(lam), np.log(mu)])
    g = np.concatenate([x, y])

    def montar_X(cols):
        k = [VARS.index(v) for v in cols]
        return np.vstack([np.hstack([ZH[:, k], ZA[:, k]]), np.hstack([ZA[:, k], ZH[:, k]])])

    avaliar = tem & (pos >= mt.MIN_JOGOS_AVALIAR) & (temporada >= 2023)
    modelos = {v: [v] for v in VARS}
    modelos["todas"] = VARS

    # A. efeito estimado com todos os jogos (offset = base fora da amostra)
    sel = np.concatenate([tem, tem])
    ll0 = (g[sel] * o[sel] - np.exp(o[sel])).sum()
    print(f"\nA. EFEITO ESTIMADO COM TODOS OS JOGOS ({int(tem.sum())}): mudança % nos gols por 1 desvio padrão da variável (± 1 EP)")
    print(f"   {'variável':<10}{'próprio time (gama)':>24}{'adversário (delta)':>24}{'p (RV, 2 gl)':>14}")
    for v in VARS:
        X = montar_X([v])
        beta, ll1, H = mt.newton(X[sel], o[sel], g[sel])
        ep = np.sqrt(np.diag(np.linalg.inv(H)))
        txt = [f"{(math.exp(b) - 1) * 100:+.2f}% ± {e * 100:.2f}" for b, e in zip(beta, ep)]
        print(f"   {v:<10}{txt[0]:>24}{txt[1]:>24}{math.exp(-2 * (ll1 - ll0) / 2):>14.3f}")

    # B. backtest walk-forward
    Xs = {k: montar_X(cols) for k, cols in modelos.items()}
    betas = {k: None for k in modelos}
    res = {"base": []}
    res.update({k: [] for k in modelos})
    linhas = []
    for s in range(2023, temporada.max() + 1):
        idx_s = np.where((temporada == s) & avaliar)[0]
        for d in np.unique(data[idx_s]):
            te = idx_s[data[idx_s] == d]
            tr = np.where(tem & (data < d))[0]
            if len(tr) < MIN_TREINO:
                continue
            tr2 = np.concatenate([tr, tr + n])
            res["base"].append(notas0(lam[te], mu[te], x[te], y[te]))
            for k, X in Xs.items():
                betas[k], _, _ = mt.newton(X[tr2], o[tr2], g[tr2], betas[k])
                res[k].append(notas0(lam[te] * np.exp(X[te] @ betas[k]), mu[te] * np.exp(X[te + n] @ betas[k]), x[te], y[te]))
            linhas.append(te)
    linhas = np.concatenate(linhas)
    res = {k: np.vstack(v) for k, v in res.items()}
    grupos = temporada[linhas]
    N = len(linhas)
    base = res["base"]
    print(f"\nB. BACKTEST WALK-FORWARD em {N} jogos (2023-2026, a partir do 100º jogo; coeficientes re-estimados a cada data)")
    print(f"   base: log-placar {base[:, 0].mean():.4f} | log V/E/D {base[:, 1].mean():.4f} | RPS {base[:, 2].mean():.4f}")
    print("   diferença vs. base (log: + = melhor; RPS: - = melhor); ± EP por jogo [EP agrupado por temporada]")
    print(f"   {'modelo':<10}{'dif. log-placar':>32}{'dif. log V/E/D':>32}{'dif. RPS':>32}{'temp. melhores (plac./VED)':>28}")
    temps = np.unique(grupos)
    for k in modelos:
        txt = []
        for col in (0, 1, 2):
            dd = res[k][:, col] - base[:, col]
            txt.append(f"{dd.mean():+.5f} ± {dd.std(ddof=1) / math.sqrt(N):.5f} [{mt.ep_agrupado(dd, grupos):.5f}]")
        dp, dv = res[k][:, 0] - base[:, 0], res[k][:, 1] - base[:, 1]
        print(f"   {k:<10}{txt[0]:>32}{txt[1]:>32}{txt[2]:>32}"
              f"{f'{sum(dp[grupos == s].mean() > 0 for s in temps)}/{len(temps)} · {sum(dv[grupos == s].mean() > 0 for s in temps)}/{len(temps)}':>28}")
    print("\n   Coeficientes finais (por desvio padrão; próprio / adversário): " + " | ".join(
        f"{v}: {betas[v][0]:+.4f}/{betas[v][1]:+.4f}" for v in VARS))
    print("\n   Por temporada, dif. log-placar (x1000) vs. base:")
    print("   " + f"{'temp.':<7}{'jogos':>6}" + "".join(f"{k:>10}" for k in modelos))
    for s in temps:
        mk = grupos == s
        print("   " + f"{s:<7}{mk.sum():>6}" + "".join(f"{(res[k][mk, 0] - base[mk, 0]).mean() * 1000:>+10.2f}" for k in modelos))


if __name__ == "__main__":
    main()
