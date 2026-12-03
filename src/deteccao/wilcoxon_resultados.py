"""Wilcoxon pareado entre os detectores a partir de uma tabela de resultados por cenário e rodada.

A tabela precisa ter as colunas: modelo, cenario, rodada e as métricas a comparar (ex.: auc).
Cada par (cenário, rodada) é um bloco: os detectores são comparados nos mesmos testes.

Para cada métrica:
  - Friedman entre os três detectores;
  - Wilcoxon pareado bilateral para cada par de detectores, com correção de Holm;
  - mediana das diferenças e número de blocos em que cada detector venceu.

Também gera a tabela-resumo (média ± desvio padrão nas rodadas) por detector e cenário:
AUC, Precision@10, Recall@10, Precision@28 (= Recall@28), delta de Cliff e quantas rodadas
tiveram Mann-Whitney significativo, em CSV e LaTeX (tabela_resumo_deteccao.*), e o gráfico
fig_deteccao_auc_p28 com AUC-ROC e Precision@28 por cenário.

Uso:
  python -m src.deteccao.wilcoxon_resultados            (procura a tabela sozinho)
  python -m src.deteccao.wilcoxon_resultados caminho/resultados_testes_estatisticos.csv
  python -m src.deteccao.wilcoxon_resultados tabela.csv --metricas auc top28_precisao --alpha 0.05
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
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


def tabela_resumo(df, saida):
    colunas = [("auc", "AUC"), ("top10_precisao", "P@10"), ("top10_revocacao", "R@10"),
               ("top28_precisao", "P@28"), ("cliffs_delta", "$\\delta$ Cliff")]
    fmt = lambda v: f"{v:.3f}".replace(".", ",")
    ordem_cen = sorted(df.cenario.unique(), key=lambda c: int(c.split(":")[1]))
    modelos = list(dict.fromkeys(df.modelo))
    curto = {"Isolation Forest": "IF", "One-Class SVM": "OCSVM", "LOF": "LOF"}
    n_rod = df.rodada.nunique()

    tex = ["\\begin{table}[t]", "\\centering", "\\scriptsize",
           f"\\caption{{Desempenho dos detectores por cenário (média $\\pm$ desvio padrão em {n_rod} rodadas). "
           "P@$k$ e R@$k$ são a precisão e o recall entre as $k$ partidas de maior score; com $k = 28$, "
           "igual ao número de investigadas, as duas coincidem. MW indica em quantas rodadas o teste de "
           "Mann-Whitney unilateral foi significativo a 5\\%. Em negrito, a maior média de cada cenário.}",
           "\\label{tab:detection}", "\\setlength{\\tabcolsep}{1.6pt}",
           "\\begin{tabular}{ll" + "c" * len(colunas) + "c}", "\\toprule",
           "Cen. & Detector & " + " & ".join(n for _, n in colunas) + " & MW \\\\", "\\midrule"]
    linhas_csv = []
    for i, cen in enumerate(ordem_cen):
        bloco = df[df.cenario == cen]
        medias = bloco.groupby("modelo")[[c for c, _ in colunas]].mean()
        for r, mod in enumerate(modelos):
            g = bloco[bloco.modelo == mod]
            cel, linha = [], {"Cenário": cen, "Detector": mod}
            for c, nome in colunas:
                m, dp = g[c].mean(), g[c].std()
                txt = fmt(m)
                if np.isclose(m, medias[c].max()):
                    txt = "\\textbf{" + txt + "}"
                cel.append(f"{txt} $\\pm$ {fmt(dp)}")
                linha[nome.replace("$\\delta$", "delta")] = f"{fmt(m)} ± {fmt(dp)}"
            sig = int(g.significativo_5pct.astype(str).str.lower().eq("true").sum())
            cel.append(f"{sig}/{len(g)}")
            linha["MW significativo"] = f"{sig}/{len(g)}"
            linhas_csv.append(linha)
            tex.append((cen if r == 0 else "") + f" & {curto.get(mod, mod)} & " + " & ".join(cel) + " \\\\")
        if i < len(ordem_cen) - 1:
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (saida / "tabela_resumo_deteccao.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    pd.DataFrame(linhas_csv).to_csv(saida / "tabela_resumo_deteccao.csv", index=False)
    print(f"Tabela-resumo salva em {saida / 'tabela_resumo_deteccao.tex'} e .csv")


def grafico_resumo(df, saida):
    """AUC-ROC e Precision@28 (média ± dp nas rodadas) por cenário, a partir da tabela de resultados."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.graficos.gerar_graficos import CORES_DETECTOR, limpar_eixos, salvar
    cores = {"Isolation Forest": CORES_DETECTOR["IF"], "LOF": CORES_DETECTOR["LOF"],
             "One-Class SVM": CORES_DETECTOR["OCSVM"]}
    cens = sorted(df.cenario.unique(), key=lambda c: int(c.split(":")[1]))
    taxa = [1 / (1 + int(c.split(":")[1])) for c in cens]
    n_rod = df.rodada.nunique()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, (col, titulo) in zip(axs, [("auc", "AUC-ROC"), ("top28_precisao", "Precision@28")]):
        for k, mod in enumerate(["Isolation Forest", "LOF", "One-Class SVM"]):
            g = df[df.modelo == mod].groupby("cenario")[col].agg(["mean", "std"]).reindex(cens)
            ax.errorbar(np.arange(len(cens)) + (k - 1) * 0.18, g["mean"], yerr=g["std"], fmt="o",
                        color=cores[mod], ms=6, mec="white", mew=1, elinewidth=1.5, label=mod, zorder=3)
        if col == "auc":
            ax.axhline(0.5, color="#666666", ls="--", lw=1)
            ax.text(len(cens) - 0.55, 0.505, "aleatório", color="#666666", ha="right", va="bottom", fontsize=8)
            ax.set_ylim(0.4, 0.75)
        else:
            ax.plot(np.arange(len(cens)), taxa, "_", color="#666666", ms=22, mew=1.5, zorder=2)
            ax.text(len(cens) - 0.7, taxa[-1], "taxa de\ninvestigadas", color="#666666", fontsize=8, va="center")
            ax.set_ylim(0.1, 0.8)
        ax.set_xticks(range(len(cens)), cens)
        ax.set_xlim(-0.5, len(cens) - 0.1)
        ax.set_xlabel("Cenário (investigadas : normais)")
        ax.set_title(f"{titulo} (média ± dp, {n_rod} rodadas)")
        limpar_eixos(ax)
    axs[0].legend(frameon=False, loc="lower left", fontsize=8)
    salvar(fig, saida, "fig_deteccao_auc_p28")


NOME_PADRAO = "resultados_testes_estatisticos.csv"


def localizar_tabela(caminho):
    """Usa o caminho dado ou procura a tabela nos lugares mais comuns."""
    if caminho is not None:
        caminho = Path(caminho).expanduser()
        if caminho.exists():
            return caminho
        raise SystemExit(f"Arquivo não encontrado: {caminho}")
    raiz = Path(__file__).resolve().parents[2]
    casa = Path.home()
    candidatos = [RESULTADOS_DETECCAO / NOME_PADRAO, raiz / NOME_PADRAO, casa / "Downloads" / NOME_PADRAO,
                  casa / "Área de trabalho" / NOME_PADRAO, casa / "Desktop" / NOME_PADRAO]
    for c in candidatos:
        if c.exists():
            return c
    for pasta in (casa / "Downloads", casa / "Área de trabalho", casa / "Desktop", raiz):
        if pasta.exists():
            achados = sorted(pasta.rglob(NOME_PADRAO))
            if achados:
                return achados[0]
    raise SystemExit(f"Não encontrei {NOME_PADRAO}. Copie o arquivo para {RESULTADOS_DETECCAO} "
                     "ou passe o caminho completo entre aspas.")


def tabela_precision_recall(df, saida):
    """Tabela do artigo: Precision@k, Recall@k (k = 5, 10, 20, 28) e AUC-ROC por modelo e cenário,
    em média ± desvio padrão nas rodadas, no formato definido pela dupla (tab:resultados)."""
    fmt = lambda m, d: f"{m:.3f} $\\pm$ {d:.3f}".replace(".", ",")
    ks = [5, 10, 20, 28]
    cens = sorted(df.cenario.unique(), key=lambda c: int(c.split(":")[1]))
    modelos = [("LOF", "LOF"), ("One-Class SVM", "OCSVM"), ("Isolation Forest", "IF")]
    t = [r"\begin{table*}[htbp]", r"\centering",
         r"\caption{Precision@$k$, Recall@$k$ e AUC-ROC por modelo e cenário (média $\pm$ desvio padrão em "
         f"{df.rodada.nunique()} rodadas).}}",
         r"\label{tab:resultados}", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{|l|l|c|c|c|c|c|c|c|c|c|}", r"\hline",
         r"\multirow{2}{*}{\textbf{Modelo}} &", r"\multirow{2}{*}{\textbf{Cenário}} &",
         r"\multicolumn{4}{c|}{\textbf{Precision@$k$}} &", r"\multicolumn{4}{c|}{\textbf{Recall@$k$}} &",
         r"\multirow{2}{*}{\textbf{AUC-ROC}} \\", r"\cline{3-10}",
         r" & & $k=5$ & $k=10$ & $k=20$ & $k=28$", r" & $k=5$ & $k=10$ & $k=20$ & $k=28$ & \\", r"\hline"]
    for nome, curto in modelos:
        t.append(rf"\multirow{{{len(cens)}}}{{*}}{{{curto}}}")
        for i, cen in enumerate(cens):
            g = df[(df.modelo == nome) & (df.cenario == cen)]
            cel = [fmt(g[f"top{k}_precisao"].mean(), g[f"top{k}_precisao"].std()) for k in ks]
            cel += [fmt(g[f"top{k}_revocacao"].mean(), g[f"top{k}_revocacao"].std()) for k in ks]
            cel.append(fmt(g["auc"].mean(), g["auc"].std()))
            t.append(f" & {cen} & " + " & ".join(cel) + r" \\")
            t.append(r"\cline{2-11}" if i < len(cens) - 1 else r"\hline")
    t += [r"\end{tabular}%", "}", r"\end{table*}"]
    (saida / "tabela_resultados.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    print(f"Tabela do artigo salva em {saida / 'tabela_resultados.tex'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tabela", type=Path, nargs="?", default=None,
                   help="caminho da tabela; se omitido, procura resultados_testes_estatisticos.csv "
                        "em results/deteccao, na pasta do projeto, em Downloads e na Área de trabalho")
    p.add_argument("--metricas", nargs="+", default=["auc", "top10_precisao", "top28_precisao"])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--saida", type=Path, default=RESULTADOS_DETECCAO)
    args, _ = p.parse_known_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    args.tabela = localizar_tabela(args.tabela)
    print(f"Lendo {args.tabela}")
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
    tabela_resumo(df, args.saida)
    tabela_precision_recall(df, args.saida)
    grafico_resumo(df, args.saida)
    print(f"\n* significativo após Holm (alpha = {args.alpha}). Salvo em {saida}")


if __name__ == "__main__":
    main()
