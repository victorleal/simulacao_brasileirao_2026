"""
Gera uma rodada completa com UM número de simulações e monta os gráficos a partir dela.

Ordem (cada etapa grava seus arquivos em dados/, e os gráficos os leem; o nº de simulações e as
demais informações da rodada aparecem na tela dos gráficos):
  1. simulacao_final.py                           modelo principal, N simulações
  2. experimentos/forcas_do_mercado.py            os 3 modelos de mercado, mesmas N simulações
  3. experimentos/intervalo_confianca.py          bootstrap (incerteza dos parâmetros), estimativa principal com N
  4. grafico_z4.py <time>                         um gráfico de posição por time
  5. grafico_proximo_jogo.py <time>               um gráfico do próximo jogo por time
  6. grafico_rodadas.py                           página com os placares simulados dos jogos que faltam, por rodada

Como rodar:
    python gerar_tudo.py                                   # 200 mil simulações, Corinthians, Grêmio e Internacional
    python gerar_tudo.py --simulacoes 1000000              # outro número de simulações
    python gerar_tudo.py --times Corinthians Vitoria       # outros times
    python gerar_tudo.py --atualizar                       # baixa os dados de novo (senão usa o cache de 6 h)
    python gerar_tudo.py --sem-bootstrap                   # pula o bootstrap (~1 min); gráficos ficam sem os intervalos
"""

import subprocess
import sys
import time
from pathlib import Path

PASTA = Path(__file__).resolve().parent


def argumento(nome, padrao):
    return sys.argv[sys.argv.index(nome) + 1] if nome in sys.argv else padrao


def times_pedidos():
    if "--times" not in sys.argv:
        return ["Corinthians", "Gremio", "Internacional"]
    i = sys.argv.index("--times") + 1
    times = []
    while i < len(sys.argv) and not sys.argv[i].startswith("--"):
        times.append(sys.argv[i])
        i += 1
    return times


def foco_pedido():
    """Times em destaque na página de rodadas (--foco A B C); vazio = padrão do grafico_rodadas.py."""
    if "--foco" not in sys.argv:
        return []
    i, foco = sys.argv.index("--foco") + 1, []
    while i < len(sys.argv) and not sys.argv[i].startswith("--"):
        foco.append(sys.argv[i])
        i += 1
    return foco


def rodar(rotulo, *args):
    print(f"\n=== {rotulo} ===", flush=True)
    inicio = time.time()
    r = subprocess.run([sys.executable, *map(str, args)], cwd=PASTA)
    if r.returncode != 0:
        raise SystemExit(f"Falhou: {rotulo}")
    print(f"({time.time() - inicio:.0f} s)", flush=True)


def main():
    n = int(argumento("--simulacoes", "200000"))
    times = times_pedidos()
    atualizar = ["--atualizar"] if "--atualizar" in sys.argv else []
    print(f"Rodada com {n:,} simulações por modelo; gráficos para: {', '.join(times)}".replace(",", "."))
    inicio = time.time()

    rodar("1/6 modelo principal", "simulacao_final.py", "--simulacoes", n, *atualizar)
    rodar("2/6 modelos de mercado", "experimentos/forcas_do_mercado.py", "--sem-backtest", "--simulacoes", n)
    if "--sem-bootstrap" not in sys.argv:
        rodar("3/6 bootstrap", "experimentos/intervalo_confianca.py", "--simulacoes", n)
    else:
        print("\n=== 3/6 bootstrap: pulado (--sem-bootstrap) ===")
    for t in times:
        rodar(f"4/6 gráfico de posição: {t}", "grafico_z4.py", t)
    for t in times:
        rodar(f"5/6 gráfico do próximo jogo: {t}", "grafico_proximo_jogo.py", t)
    rodar("6/6 página de rodadas (placares simulados)", "grafico_rodadas.py", *foco_pedido())

    rodar("extra: página de verificação do modelo", "grafico_verificacao.py")

    print(f"\nPronto em {time.time() - inicio:.0f} s. Gráficos em {PASTA / 'graficos'}")


if __name__ == "__main__":
    main()
