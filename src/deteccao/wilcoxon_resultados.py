"""Wilcoxon pareado entre os detectores a partir de uma tabela de resultados por cenário e rodada.

A tabela precisa ter as colunas: modelo, cenario, rodada e as métricas a comparar (ex.: auc).
Cada par (cenário, rodada) é um bloco: os detectores são comparados nos mesmos testes.

Para cada métrica:
  - Friedman entre os três detectores;
  - Wilcoxon pareado bilateral para cada par de detectores, com correção de Holm;
  - mediana das diferenças e número de blocos em que cada detector venceu.

Uso:
  python -m src.deteccao.wilcoxon_resultados caminho/resultados_testes_estatisticos.csv
  python -m src.deteccao.wilcoxon_resultados tabela.csv --metricas auc top28_precisao --alpha 0.05
"""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from src.config import RESULTADOS_DETECCAO


def holm(pvalores):
    """Correção de Holm-Bonferroni (p ajustados, na ordem original)."""
    ordem = sorted(range(len(pvalores)), key=lambda i: pvalores[i])
    m, ajustados, maximo = len(pvalores), [0.0] * len(pvalores), 0.0
    for pos, i in enumerate(ordem):
        maximo = max(maximo, min(1.0, (m - pos) * pvalores[i]))
        ajustados[i] = maximo
    return ajustados


def comparar(df, metrica, alpha):
    tabela = df.pivot_table(index=["cenario", "rodada"], columns="modelo", values=metrica)
    tabela = tabela.dropna()
    modelos = list(tabela.columns)
    fried = friedmanchisquare(*[tabela[m] for m in modelos])
    postos = tabela.rank(axis=1, ascending=False).mean()  # posto 1 = melhor

    linhas = []
    for a, b in combinations(modelos, 2):
        dif = tabela[a] - tabela[b]
        res = wilcoxon(tabela[a], tabela[b], alternative="two-sided", zero_method="wilcox")
        linhas.append({
            "metrica": metrica, "modelo_a": a, "modelo_b": b, "n_blocos": len(dif),
            "media_a": tabela[a].mean(), "media_b": tabela[b].mean(),
            "mediana_diferenca": dif.median(),
            "vitorias_a": int((dif > 0).sum()), "vitorias_b": int((dif < 0).sum()),
            "empates": int((dif == 0).sum()),
            "W": res.statistic, "p": res.pvalue,
        })
    res = pd.DataFrame(linhas)
    res["p_holm"] = holm(res["p"].tolist())
    res["significativo"] = res["p_holm"] < alpha
    return res, fried, postos


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tabela", type=Path)
    p.add_argument("--metricas", nargs="+", default=["auc", "top10_precisao", "top28_precisao"])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--saida", type=Path, default=RESULTADOS_DETECCAO)
    args, _ = p.parse_known_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.tabela)
    todos = []
    for metrica in args.metricas:
        res, fried, postos = comparar(df, metrica, args.alpha)
        todos.append(res)
        print(f"\n=== {metrica} ({res.n_blocos.iloc[0]} blocos = cenário x rodada) ===")
        print(f"Friedman: chi2 = {fried.statistic:.3f}, p = {fried.pvalue:.4g}")
        print("Posto médio (1 = melhor): " + ", ".join(f"{m} {v:.2f}" for m, v in postos.sort_values().items()))
        for _, r in res.iterrows():
            marca = "*" if r.significativo else " "
            print(f" {marca} {r.modelo_a} x {r.modelo_b}: médias {r.media_a:.3f} x {r.media_b:.3f} | "
                  f"vitórias {r.vitorias_a}-{r.vitorias_b} | W = {r.W:.1f}, p = {r.p:.4f}, p Holm = {r.p_holm:.4f}")
    saida = args.saida / "wilcoxon_resultados.csv"
    pd.concat(todos).to_csv(saida, index=False)
    print(f"\n* significativo após Holm (alpha = {args.alpha}). Salvo em {saida}")


if __name__ == "__main__":
    main()
