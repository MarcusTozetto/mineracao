"""Gera os gráficos do artigo e da apresentação a partir dos resultados do pipeline.

Gráficos (PNG para os slides e PDF para o LaTeX), salvos em results/figures:
  1. fig_imputacao_mae        MAE de cada método de imputação por percentual de ausência
  2. fig_deteccao_auc_ap      AUC-ROC e AP dos detectores por cenário (média ± dp nas repetições)
  3. fig_scores_<cen>_r<r>    percentil do score de investigadas e normais em um teste
  4. fig_progresso_temporada  percentil médio das investigadas x progresso da temporada
  5. fig_calibracao_mercado   probabilidade implícita das odds x frequência observada
  6. fig_curvas_roc_pr        curvas ROC e precision-recall médias por cenário
  7. tabela_metricas          AUC, AP, precision@k e recall@k (média ± dp) em CSV e LaTeX
  8. fig_validacao_temporal   treino, validação e teste de cada fold da imputação
  9. fig_ranking_<cen>_r<r>   partidas ordenadas pelo score de cada detector em um teste
 11. fig_ranking_<det>_r<r>   ranking de um detector nos quatro cenários (um arquivo por detector)
 12. tabela_roc              curva ROC em tabela: TPR em taxas de falsos positivos fixas e AUC
 10. tabela_imputacao         MAE (média ± dp nos folds) de cada método de imputação, em CSV e LaTeX

Uso:
  python main.py graficos
  python -m src.graficos.gerar_graficos --cenario 1_1 --repeticao 1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from src.config import DADOS_PROCESSADOS, FIGURAS, RESULTADOS_DETECCAO, RESULTADOS_IMPUTACAO

# ------------------------------------------------------------------ estilo
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666",
})
TEXTO, CINZA, GRADE = "#191919", "#9c9c9c", "#e6e6e6"
# imputação: cores antigas da apresentação parcial (paleta padrão do matplotlib)
CORES_IMPUTACAO = {"MICE": "#1f77b4", "MissForest": "#ff7f0e", "KNN": "#2ca02c",
                   "GAIN": "#d62728", "Mediana": "#9467bd"}
CORES_DETECTOR = {"IF": "#257de0", "LOF": "#f47230", "OCSVM": "#00b894"}
NOMES_DETECTOR = {"IF": "Isolation Forest", "LOF": "LOF", "OCSVM": "One-Class SVM"}
CORES_FOLD = {"Treino": "#d9d9d9", "Validação": "#f47230", "Teste": "#257de0"}
# investigadas x normais (cores padrão)
COR_INVESTIGADA, COR_NORMAL = "#257de0", "#9c9c9c"
CENARIOS = ["1:1", "1:2", "1:3", "1:4"]

# separador decimal com vírgula
VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def limpar_eixos(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="y", color=GRADE, linewidth=0.6, zorder=0)
    ax.yaxis.set_major_formatter(VIRGULA)


def salvar(fig, saida, nome):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(saida / f"{nome}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  {nome}.png / .pdf")


# ------------------------------------------------------------------ 1. imputação
def grafico_imputacao(saida):
    """Tempo, RMSE e MAE médios de cada método por percentual de ausência (mesmo formato da apresentação parcial)."""
    paineis = [("tempo_total", "Tempo médio de execução", "Tempo médio (s)"),
               ("RMSE", "RMSE por percentual de dados ausentes", "RMSE"),
               ("MAE", "MAE por percentual de dados ausentes", "MAE")]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for arquivo, nome in [("mice", "MICE"), ("missforest", "MissForest"), ("knn", "KNN"),
                          ("gain", "GAIN"), ("mediana", "Mediana")]:
        caminho = RESULTADOS_IMPUTACAO / f"resultados_{arquivo}_kfold.csv"
        if not caminho.exists():
            print(f"  [aviso] {caminho.name} não encontrado; {nome} fica fora do gráfico")
            continue
        d = pd.read_csv(caminho)
        if "mecanismo" not in d.columns:  # resultado do protocolo antigo (MCAR)
            print(f"  [aviso] {caminho.name} é do protocolo antigo; rode o experimento de novo")
            continue
        g = d[d.variavel == "GERAL"].groupby("percentual")[[c for c, _, _ in paineis]].mean()
        for ax, (col, _, _) in zip(axs, paineis):
            ax.plot(g.index, g[col], "-o", color=CORES_IMPUTACAO[nome], lw=1.8, ms=4.5, label=nome)
    for ax, (_, titulo, rotulo) in zip(axs, paineis):
        ax.set_title(titulo, color=TEXTO)
        ax.set_xlabel("Dados ausentes (%)")
        ax.set_ylabel(rotulo)
        ax.set_xticks([10, 20, 30, 40])
        limpar_eixos(ax)
        ax.grid(axis="x", color=GRADE, linewidth=0.6, zorder=0)
        ax.legend(frameon=True, fontsize=7, framealpha=0.9)
    salvar(fig, saida, "fig_imputacao_mae")


# ------------------------------------------------------------------ 2. AUC e AP
def grafico_auc_ap(saida, dir_det):
    m = pd.read_csv(dir_det / "metricas_repeticoes.csv")
    n_rep = m["repeticao"].nunique() if "repeticao" in m.columns else "?"
    taxa = [1 / (1 + int(c.split(":")[1])) for c in CENARIOS]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, (metrica, titulo) in zip(axs, [("auc_roc", "AUC-ROC"), ("average_precision", "Average precision")]):
        for k, mod in enumerate(["IF", "LOF", "OCSVM"]):
            g = m[m.modelo == mod].groupby("proporcao")[metrica].agg(["mean", "std"]).reindex(CENARIOS)
            ax.errorbar(np.arange(4) + (k - 1) * 0.18, g["mean"], yerr=g["std"], fmt="o",
                        color=CORES_DETECTOR[mod], ms=6, mec="white", mew=1, elinewidth=1.5,
                        label=NOMES_DETECTOR[mod], zorder=3)
        if metrica == "auc_roc":
            ax.axhline(0.5, color="#666666", ls="--", lw=1)
            ax.text(3.45, 0.505, "aleatório", color="#666666", ha="right", va="bottom", fontsize=8)
            ax.set_ylim(0.4, 0.75)
        else:  # AP esperada ao acaso = taxa de investigadas
            ax.plot(np.arange(4), taxa, "_", color="#666666", ms=22, mew=1.5, zorder=2)
            ax.text(3.3, taxa[-1], "taxa de\ninvestigadas", color="#666666", fontsize=8, va="center")
            ax.set_ylim(0.1, 0.75)
        ax.set_xticks(range(4), CENARIOS)
        ax.set_xlim(-0.5, 3.9)
        ax.set_xlabel("Cenário (investigadas : normais)")
        ax.set_title(f"{titulo} (média ± dp, {n_rep} repetições)")
        limpar_eixos(ax)
    axs[0].legend(frameon=False, loc="lower left", fontsize=8)
    salvar(fig, saida, "fig_deteccao_auc_ap")


# ------------------------------------------------------------------ 3. scores de um teste
def grafico_scores(saida, dir_det, cenario, repeticao):
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, mod in zip(axs, ["IF", "LOF", "OCSVM"]):
        d = pd.read_csv(dir_det / f"repeticao_{repeticao}" / "scores" / f"teste_{mod}_{cenario}.csv")
        y, s = d.investigada, d.anomalia_score
        pct = s.rank(pct=True)
        for i, (rotulo, cor) in enumerate([(0, COR_NORMAL), (1, COR_INVESTIGADA)]):
            v = pct[y == rotulo].values
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=22, color=cor,
                       edgecolor="white", linewidth=0.8, zorder=3)
            ax.hlines(np.median(v), i - 0.28, i + 0.28, color=TEXTO, lw=2, zorder=4)
        n0, n1 = int((y == 0).sum()), int((y == 1).sum())
        ax.set_xticks([0, 1], [f"Normais\n(n = {n0})", f"Investigadas\n(n = {n1})"])
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(0, 1.03)
        auc = f"{roc_auc_score(y, s):.3f}".replace(".", ",")
        ax.set_title(f"{NOMES_DETECTOR[mod]}\nAUC = {auc}", color=TEXTO)
        limpar_eixos(ax)
    axs[0].set_ylabel("Percentil do score no teste")
    salvar(fig, saida, f"fig_scores_{cenario}_r{repeticao}")


# ------------------------------------------------------------------ 4. progresso da temporada
def grafico_progresso(saida, dir_det, cenario="1_4"):
    chave = ["Div", "Season", "Date", "HomeTeam", "AwayTeam"]
    partes = []
    for pasta in sorted(dir_det.glob("repeticao_*")):
        for mod in ["IF", "LOF", "OCSVM"]:
            arq = pasta / "scores" / f"teste_{mod}_{cenario}.csv"
            if arq.exists():
                d = pd.read_csv(arq, usecols=chave + ["investigada", "progresso", "anomalia_score"])
                d["pct"] = d.anomalia_score.rank(pct=True)
                partes.append(d)
    a = pd.concat(partes)
    inv = (a[a.investigada == 1].groupby(chave)
           .agg(pct=("pct", "mean"), prog=("progresso", "first")).reset_index())

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axvspan(0.85, 1.02, color="#f2f2f2", zorder=0)
    ax.text(0.935, 0.03, "reta final", ha="center", color="#666666", fontsize=8)
    ax.scatter(inv.prog, inv.pct, s=40, color=CORES_DETECTOR["IF"], edgecolor="white", lw=1, zorder=3)
    coef = np.polyfit(inv.prog, inv.pct, 1)
    xx = np.linspace(inv.prog.min(), 1, 50)
    ax.plot(xx, np.polyval(coef, xx), color=TEXTO, lw=1.2, ls="--", zorder=2)
    # nomeia a mais e as duas menos suspeitas
    for _, r in inv.sort_values("pct").iloc[[0, 1, -1]].iterrows():
        desloc = (-8, -9) if r.pct > 0.9 else (-6, 0)
        ax.annotate(f"{r.HomeTeam}–{r.AwayTeam}", (r.prog, r.pct), xytext=desloc,
                    textcoords="offset points", ha="right", va="center", fontsize=7, color="#444444")
    ax.set_xlim(0.5, 1.02)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.set_xlabel("Progresso da temporada (0 = início, 1 = última rodada)")
    ax.set_ylabel(f"Percentil médio do score (teste {cenario.replace('_', ':')})")
    limpar_eixos(ax)
    salvar(fig, saida, "fig_progresso_temporada")


# ------------------------------------------------------------------ 5. calibração do mercado
def grafico_calibracao(saida):
    arq = DADOS_PROCESSADOS / "futebol_base_rotulada.csv"
    if not arq.exists():
        print(f"  [aviso] {arq.name} não encontrado; pulei a calibração")
        return
    d = pd.read_csv(arq, usecols=["FTR", "FTHG", "FTAG", "prob_casa", "prob_fora", "prob_mais25"])
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    bins = np.arange(0, 1.0001, 0.05)
    for col, real, rotulo, cor in [
        ("prob_casa", d.FTR == "H", "Vitória do mandante", "#257de0"),
        ("prob_fora", d.FTR == "A", "Vitória do visitante", "#f47230"),
        ("prob_mais25", (d.FTHG + d.FTAG) > 2.5, "Mais de 2,5 gols", "#00b894"),
    ]:
        s = pd.DataFrame({"p": d[col], "r": real.astype(float)}).dropna()
        s["faixa"] = pd.cut(s.p, bins)
        g = s.groupby("faixa", observed=True).agg(p=("p", "mean"), r=("r", "mean"), n=("r", "size"))
        g = g[g.n >= 200]  # faixas com poucas partidas são ruído
        ax.plot(g.p, g.r, "-o", color=cor, lw=2, ms=4.5, mec="white", mew=0.8, label=rotulo, zorder=3)
    ax.plot([0, 1], [0, 1], "--", color="#666666", lw=1, label="Calibração perfeita")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.set_xlabel("Probabilidade implícita nas odds")
    ax.set_ylabel("Frequência observada")
    limpar_eixos(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    salvar(fig, saida, "fig_calibracao_mercado")


# ------------------------------------------------------------------ 6. curvas ROC e PR
def grafico_curvas(saida, dir_det):
    """Curva média nas repetições: interpola cada repetição em uma grade comum e tira a média."""
    grade = np.linspace(0, 1, 201)
    pastas = sorted(dir_det.glob("repeticao_*"))
    if not pastas:
        raise FileNotFoundError(f"nenhuma pasta repeticao_* em {dir_det}")
    fig, axs = plt.subplots(2, 4, figsize=(7.4, 4.3), sharex=True, sharey="row")
    for j, cen in enumerate(CENARIOS):
        c = cen.replace(":", "_")
        for mod in ["IF", "LOF", "OCSVM"]:
            tprs, precs, aucs, aps = [], [], [], []
            for pasta in pastas:
                arq = pasta / "scores" / f"teste_{mod}_{c}.csv"
                if not arq.exists():
                    continue
                d = pd.read_csv(arq, usecols=["investigada", "anomalia_score"])
                y, s = d.investigada.values, d.anomalia_score.values
                fpr, tpr, _ = roc_curve(y, s)
                tprs.append(np.interp(grade, fpr, tpr))
                prec, rec, _ = precision_recall_curve(y, s)
                # precisão interpolada: melhor precisão com recall >= r
                # (o sklearn devolve o recall em ordem decrescente)
                prec_int = np.maximum.accumulate(prec)
                precs.append(np.interp(grade, rec[::-1], prec_int[::-1]))
                aucs.append(roc_auc_score(y, s))
            if not tprs:
                continue
            cor = CORES_DETECTOR[mod]
            axs[0, j].plot(grade, np.mean(tprs, axis=0), color=cor, lw=1.8, label=NOMES_DETECTOR[mod])
            axs[1, j].plot(grade, np.mean(precs, axis=0), color=cor, lw=1.8)
        taxa = 1 / (1 + int(cen.split(":")[1]))
        axs[0, j].plot([0, 1], [0, 1], "--", color="#999999", lw=0.9)
        axs[1, j].axhline(taxa, ls="--", color="#999999", lw=0.9)
        axs[0, j].set_title(f"Cenário {cen}")
        axs[1, j].set_xlabel("Recall")
        axs[0, j].set_xlabel("Taxa de falsos positivos")
        for ax in axs[:, j]:
            limpar_eixos(ax)
            ax.xaxis.set_major_formatter(VIRGULA)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
    axs[0, 0].set_ylabel("Taxa de verdadeiros positivos")
    axs[1, 0].set_ylabel("Precisão")
    axs[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
    salvar(fig, saida, "fig_curvas_roc_pr")


# ------------------------------------------------------------------ 7. tabela de métricas
def tabela_metricas(saida, dir_det, ks=(10, 28)):
    m = pd.read_csv(dir_det / "metricas_repeticoes.csv")
    colunas = [("auc_roc", "AUC"), ("average_precision", "AP")]
    n_inv = int(m["n_investigadas"].iloc[0])
    for k in ks:
        colunas.append((f"precision_at_{k}", f"P@{k}"))
        if k != n_inv:  # com k = nº de investigadas, precision@k e recall@k são iguais
            colunas.append((f"recall_at_{k}", f"R@{k}"))
    linhas = []
    for cen in CENARIOS:
        for mod in ["IF", "LOF", "OCSVM"]:
            g = m[(m.modelo == mod) & (m.proporcao == cen)]
            linha = {"Cenário": cen, "Detector": mod}
            for col, nome in colunas:
                linha[nome] = f"{g[col].mean():.3f} ± {g[col].std():.3f}".replace(".", ",")
            linhas.append(linha)
    t = pd.DataFrame(linhas)
    t.to_csv(saida / "tabela_metricas.csv", index=False)

    # LaTeX (booktabs), maior média de cada coluna em negrito dentro do cenário
    nomes = [n for _, n in colunas]
    tex = ["\\begin{table}[t]", "\\centering", "\\scriptsize",
           "\\caption{Métricas dos detectores por cenário (média $\\pm$ desvio padrão nas repetições). "
           f"P@$k$ e R@$k$ são a precisão e o recall entre as $k$ partidas de maior score; com $k = {n_inv}$, "
           "igual ao número de investigadas, as duas coincidem. Em negrito, a maior média de cada cenário.}",
           "\\label{tab:metricas}",
           "\\setlength{\\tabcolsep}{3pt}",
           "\\begin{tabular}{ll" + "c" * len(nomes) + "}", "\\toprule",
           "Cen. & Detector & " + " & ".join(nomes) + " \\\\", "\\midrule"]
    for i, cen in enumerate(CENARIOS):
        bloco = t[t["Cenário"] == cen]
        medias = {n: bloco[n].str.split(" ").str[0].str.replace(",", ".").astype(float) for n in nomes}
        for r, (_, linha) in enumerate(bloco.iterrows()):
            celulas = []
            for n in nomes:
                v = linha[n].replace("±", "$\\pm$")
                if medias[n].iloc[r] == medias[n].max():
                    v = "\\textbf{" + v.split(" ")[0] + "} " + " ".join(v.split(" ")[1:])
                celulas.append(v)
            tex.append((cen if r == 0 else "") + " & " + linha["Detector"] + " & " + " & ".join(celulas) + " \\\\")
        if i < len(CENARIOS) - 1:
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (saida / "tabela_metricas.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("  tabela_metricas.csv / .tex")


# ------------------------------------------------------------------ 8. validação temporal
def grafico_validacao_temporal(saida):
    """Mesma divisão de src/imputacao/protocolo.py: treino até t-2, validação t-1, teste t."""
    from src.imputacao.protocolo import N_FOLDS, TEMPORADA_INICIAL
    arq = DADOS_PROCESSADOS / "futebol_base_rotulada.csv"
    if arq.exists():
        temporadas = sorted(t for t in pd.read_csv(arq, usecols=["Season"]).Season.unique()
                            if t >= TEMPORADA_INICIAL)
    else:  # sem a base, monta a lista a partir da temporada inicial
        ano = int(TEMPORADA_INICIAL[:4])
        temporadas = [f"{a}_{(a + 1) % 100:02d}" for a in range(ano, ano + N_FOLDS + 10)]
    n = len(temporadas)
    rotulos = [f"{t[2:4]}/{t[-2:]}" for t in temporadas]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for fold, i_teste in enumerate(range(n - N_FOLDS, n), start=1):
        y = N_FOLDS - fold
        for i in range(n):
            papel = ("Treino" if i < i_teste - 1 else "Validação" if i == i_teste - 1
                     else "Teste" if i == i_teste else None)
            if papel:
                ax.add_patch(Rectangle((i + 0.06, y + 0.12), 0.88, 0.76, color=CORES_FOLD[papel], lw=0))
            else:
                ax.add_patch(Rectangle((i + 0.06, y + 0.12), 0.88, 0.76, fill=False, ec=GRADE, lw=0.6))
        ax.text(-0.25, y + 0.5, f"Fold {fold}", ha="right", va="center", fontsize=8, color=TEXTO)
    for i, r in enumerate(rotulos):
        ax.text(i + 0.5, -0.2, r, ha="center", va="top", rotation=90, fontsize=7, color="#666666")
    ax.text(n / 2, -1.55, "Temporada", ha="center", va="top", fontsize=9, color=TEXTO)
    ax.set_xlim(-1.8, n + 0.1)
    ax.set_ylim(-1.9, N_FOLDS + 0.3)
    ax.axis("off")
    ax.legend(handles=[Patch(color=c, label=r) for r, c in CORES_FOLD.items()], loc="upper center",
              bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False, fontsize=8.5)
    salvar(fig, saida, "fig_validacao_temporal")


# ------------------------------------------------------------------ 9. ranking das partidas
def grafico_ranking(saida, dir_det, cenario, repeticao):
    """Barras com as partidas do teste ordenadas pelo score (normalizado em 0-1) de cada detector."""
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.6), sharey=True)
    for ax, mod in zip(axs, ["IF", "OCSVM", "LOF"]):
        d = pd.read_csv(dir_det / f"repeticao_{repeticao}" / "scores" / f"teste_{mod}_{cenario}.csv",
                        usecols=["investigada", "anomalia_score"])
        s = d.anomalia_score
        d["score"] = (s - s.min()) / (s.max() - s.min())
        d = d.sort_values("score", ascending=False).reset_index(drop=True)
        cores = np.where(d.investigada == 1, COR_INVESTIGADA, COR_NORMAL)
        ax.bar(np.arange(len(d)), d.score, width=0.8, color=cores, lw=0)
        n_top = int((d.investigada == 1).sum())
        acertos = int(d.investigada.iloc[:n_top].sum())
        ax.set_title(f"{NOMES_DETECTOR[mod]}: {acertos} das {n_top} primeiras são investigadas",
                     loc="left", color=TEXTO)
        ax.set_xlim(-0.8, len(d) - 0.2)
        ax.set_xticks([])
        ax.set_ylabel("Score")
        limpar_eixos(ax)
    axs[-1].set_xlabel("Partidas ordenadas pelo score de anomalia")
    axs[0].legend(handles=[Patch(color=COR_INVESTIGADA, label="Investigadas"),
                           Patch(color=COR_NORMAL, label="Normais")],
                  frameon=False, fontsize=8, loc="upper right")
    salvar(fig, saida, f"fig_ranking_{cenario}_r{repeticao}")


# ------------------------------------------------------------------ 10. tabela de imputação
def tabela_imputacao(saida):
    linhas = []
    for arquivo, nome in [("mice", "MICE"), ("missforest", "MissForest"), ("knn", "KNN"),
                          ("gain", "GAIN"), ("mediana", "Mediana")]:
        caminho = RESULTADOS_IMPUTACAO / f"resultados_{arquivo}_kfold.csv"
        if not caminho.exists():
            continue
        d = pd.read_csv(caminho)
        if "mecanismo" not in d.columns:  # protocolo antigo
            continue
        g = d[d.variavel == "GERAL"].groupby("percentual").MAE.agg(["mean", "std"])
        linhas.append((nome, g))
    if not linhas:
        return
    percentuais = linhas[0][1].index.tolist()
    melhor = {p: min(g.loc[p, "mean"] for _, g in linhas) for p in percentuais}
    fmt = lambda v: f"{v:.3f}".replace(".", ",")

    csv = pd.DataFrame({nome: [f"{fmt(g.loc[p, 'mean'])} ± {fmt(g.loc[p, 'std'])}" for p in percentuais]
                        for nome, g in linhas}, index=[f"{p:g}%" for p in percentuais]).T
    csv.to_csv(saida / "tabela_imputacao.csv")

    tex = ["\\begin{table}[t]", "\\centering", "\\small",
           "\\caption{MAE (média $\\pm$ desvio padrão nos 10 folds temporais) por método e percentual "
           "de ausência MNAR. Em negrito, o menor erro de cada coluna.}",
           "\\label{tab:imputation}",
           "\\begin{tabular}{l" + "c" * len(percentuais) + "}", "\\toprule",
           "Método & " + " & ".join(f"{p:g}\\%" for p in percentuais) + " \\\\", "\\midrule"]
    for nome, g in linhas:
        cel = []
        for p in percentuais:
            m = fmt(g.loc[p, "mean"])
            if g.loc[p, "mean"] == melhor[p]:
                m = "\\textbf{" + m + "}"
            cel.append(f"{m} $\\pm$ {fmt(g.loc[p, 'std'])}")
        tex.append(f"{nome} & " + " & ".join(cel) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (saida / "tabela_imputacao.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("  tabela_imputacao.csv / .tex")


# ------------------------------------------------------------------ 11. ranking por detector nos 4 cenários
def grafico_ranking_cenarios(saida, dir_det, repeticao):
    for mod in ["IF", "OCSVM", "LOF"]:
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True)
        for ax, cen in zip(axs.flat, CENARIOS):
            c = cen.replace(":", "_")
            d = pd.read_csv(dir_det / f"repeticao_{repeticao}" / "scores" / f"teste_{mod}_{c}.csv",
                            usecols=["investigada", "anomalia_score"])
            s = d.anomalia_score
            d["score"] = (s - s.min()) / (s.max() - s.min())
            d = d.sort_values("score", ascending=False).reset_index(drop=True)
            cores = np.where(d.investigada == 1, COR_INVESTIGADA, COR_NORMAL)
            ax.bar(np.arange(len(d)), d.score, width=0.8, color=cores, lw=0)
            n_inv = int((d.investigada == 1).sum())
            acertos = int(d.investigada.iloc[:n_inv].sum())
            ax.set_title(f"Cenário {cen}: {acertos} de {n_inv} no topo", loc="left", color=TEXTO, fontsize=8.5)
            ax.set_xlim(-0.8, len(d) - 0.2)
            ax.set_xticks([])
            limpar_eixos(ax)
        for ax in axs[:, 0]:
            ax.set_ylabel("Score")
        for ax in axs[1, :]:
            ax.set_xlabel("Partidas ordenadas pelo score", fontsize=8)
        axs[0, 1].legend(handles=[Patch(color=COR_INVESTIGADA, label="Investigadas"),
                                  Patch(color=COR_NORMAL, label="Normais")],
                         frameon=False, fontsize=7.5, loc="upper right")
        fig.suptitle({"LOF": "Local Outlier Factor"}.get(mod, NOMES_DETECTOR[mod]), x=0.02, ha="left", fontsize=10, color=TEXTO)
        salvar(fig, saida, f"fig_ranking_{mod}_r{repeticao}")


# ------------------------------------------------------------------ 12. curva ROC em tabela
def tabela_roc(saida, dir_det, fprs=(0.05, 0.10, 0.20, 0.50)):
    """Taxa de verdadeiros positivos (recall) em taxas de falsos positivos fixas, média ± dp nas repetições."""
    pastas = sorted(dir_det.glob("repeticao_*"))
    if not pastas:
        raise FileNotFoundError(f"nenhuma pasta repeticao_* em {dir_det}")
    fmt = lambda v: f"{v:.3f}".replace(".", ",")
    nomes = [f"TPR@{int(f * 100)}\\%" for f in fprs] + ["AUC"]
    linhas, csv = [], []
    for cen in CENARIOS:
        c = cen.replace(":", "_")
        bloco = []
        for mod in ["IF", "LOF", "OCSVM"]:
            vals = []
            for pasta in pastas:
                d = pd.read_csv(pasta / "scores" / f"teste_{mod}_{c}.csv", usecols=["investigada", "anomalia_score"])
                fpr, tpr, _ = roc_curve(d.investigada, d.anomalia_score)
                # TPR alcançado sem passar da taxa de falsos positivos fixada
                vals.append([tpr[fpr <= f].max() for f in fprs] + [roc_auc_score(d.investigada, d.anomalia_score)])
            v = np.array(vals)
            bloco.append((mod, v.mean(axis=0), v.std(axis=0, ddof=1)))
        linhas.append((cen, bloco))
    tex = ["\\begin{table}[t]", "\\centering", "\\scriptsize",
           "\\caption{Curva ROC em tabela: taxa de verdadeiros positivos (fração das investigadas encontradas) "
           "quando se aceita no máximo 5\\%, 10\\%, 20\\% e 50\\% de falsos positivos, e a AUC-ROC "
           f"(média $\\pm$ desvio padrão em {len(pastas)} repetições). Em negrito, a maior média de cada cenário.}}",
           "\\label{tab:roc}", "\\setlength{\\tabcolsep}{2.5pt}",
           "\\begin{tabular}{ll" + "c" * len(nomes) + "}", "\\toprule",
           "Cen. & Detector & " + " & ".join(nomes) + " \\\\", "\\midrule"]
    for i, (cen, bloco) in enumerate(linhas):
        maior = np.max([m for _, m, _ in bloco], axis=0)
        for r, (mod, m, dp) in enumerate(bloco):
            cel = []
            for j in range(len(nomes)):
                txt = fmt(m[j])
                if np.isclose(m[j], maior[j]):
                    txt = "\\textbf{" + txt + "}"
                cel.append(f"{txt} $\\pm$ {fmt(dp[j])}")
            tex.append((cen if r == 0 else "") + f" & {mod} & " + " & ".join(cel) + " \\\\")
            csv.append({"Cenário": cen, "Detector": mod,
                        **{n.replace("\\", ""): f"{fmt(m[j])} ± {fmt(dp[j])}" for j, n in enumerate(nomes)}})
        if i < len(linhas) - 1:
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (saida / "tabela_roc.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    pd.DataFrame(csv).to_csv(saida / "tabela_roc.csv", index=False)
    print("  tabela_roc.csv / .tex")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deteccao", type=Path, default=RESULTADOS_DETECCAO,
                   help="pasta com metricas_repeticoes.csv e repeticao_*/")
    p.add_argument("--saida", type=Path, default=FIGURAS)
    p.add_argument("--cenario", default="1_1", help="cenário do gráfico de scores (ex.: 1_1)")
    p.add_argument("--repeticao", type=int, default=1, help="repetição do gráfico de scores")
    args, _ = p.parse_known_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    print(f"Salvando em {args.saida}")
    tarefas = [
        ("imputação", lambda: grafico_imputacao(args.saida)),
        ("tabela de imputação", lambda: tabela_imputacao(args.saida)),
        ("AUC e AP", lambda: grafico_auc_ap(args.saida, args.deteccao)),
        ("scores", lambda: grafico_scores(args.saida, args.deteccao, args.cenario, args.repeticao)),
        ("progresso da temporada", lambda: grafico_progresso(args.saida, args.deteccao)),
        ("calibração", lambda: grafico_calibracao(args.saida)),
        ("curvas ROC e PR", lambda: grafico_curvas(args.saida, args.deteccao)),
        ("tabela de métricas", lambda: tabela_metricas(args.saida, args.deteccao)),
        ("curva ROC em tabela", lambda: tabela_roc(args.saida, args.deteccao)),
        ("validação temporal", lambda: grafico_validacao_temporal(args.saida)),
        ("ranking", lambda: grafico_ranking(args.saida, args.deteccao, args.cenario, args.repeticao)),
        ("ranking por detector", lambda: grafico_ranking_cenarios(args.saida, args.deteccao, args.repeticao)),
    ]
    # um gráfico sem dados não impede os outros
    for nome, tarefa in tarefas:
        try:
            tarefa()
        except (FileNotFoundError, ValueError) as e:
            plt.close("all")
            print(f"  [aviso] {nome}: pulado ({type(e).__name__}: {e})")
            print("          rode antes a etapa que gera esses resultados (imputacao ou deteccao)")

if __name__ == "__main__":
    main()
