"""
Gráficos do pipeline.

- grafico_scores: barras do score normalizado (0-1) por partida, no mesmo
  estilo do grafico.py original, um por modelo x cenário.
- grafico_auc_comparacao: AUC-ROC com IC 95% por cenário e modelo.
- grafico_curvas_roc: curvas ROC de todos os modelos, um painel por cenário.
- grafico_sensibilidade: métrica x valor do hiperparâmetro, uma linha por cenário.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from sklearn.metrics import roc_curve

# Paleta do grafico.py original
FUNDO = "#F8FAFC"
COR_INVESTIGADA = "#E76F51"
COR_NORMAL = "#4C9F70"
TEXTO_TITULO = "#1E293B"
TEXTO_EIXO = "#334155"
TEXTO_TICK = "#475569"
GRADE = "#94A3B8"
BORDA = "#CBD5E1"

# Modelos: matizes categóricos fixos (identidade)
CORES_MODELOS = {"LOF": "#257de0", "OCSVM": "#f47230", "IF": "#00b894"}
MARCADORES_MODELOS = {"LOF": "o", "OCSVM": "s", "IF": "^"}

# Cenários são ordinais (1:1 -> 1:4, desbalanceamento crescente):
# um único matiz, do claro ao escuro, + marcador diferente
CORES_CENARIOS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
MARCADORES_CENARIOS = ["o", "s", "^", "D"]

ROTULOS_METRICAS = {
    "auc_roc": "AUC-ROC",
    "average_precision": "Average precision (AUC-PR)",
}


def rotulo_metrica(m):
    if m in ROTULOS_METRICAS:
        return ROTULOS_METRICAS[m]
    if m.startswith("precision_at_"):
        return f"Precision@{m.split('_')[-1]}"
    if m.startswith("recall_at_"):
        return f"Recall@{m.split('_')[-1]}"
    return m


def _estilo_eixo(ax):
    ax.set_facecolor(FUNDO)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35, color=GRADE)
    ax.set_axisbelow(True)
    for lado in ["top", "right", "left"]:
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(BORDA)
    ax.tick_params(axis="y", length=0, pad=8, colors=TEXTO_TICK)
    ax.tick_params(axis="x", colors=TEXTO_TICK)


def _cor_modelo(m, i):
    paleta = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    return CORES_MODELOS.get(m, paleta[i % len(paleta)])


# ------------------------------------------------------------------
# 1. Barras de score (estilo grafico.py)
# ------------------------------------------------------------------

def grafico_scores(score, y, titulo, caminho, limiar=None, dpi=300):
    score = np.asarray(score, dtype=float)
    y = np.asarray(y)

    s_min, s_max = score.min(), score.max()
    if s_max != s_min:
        norm = (score - s_min) / (s_max - s_min)
    else:
        norm = np.zeros_like(score)

    ordem = np.argsort(-norm, kind="mergesort")
    valores = norm[ordem]
    cores = np.where(y[ordem] == 1, COR_INVESTIGADA, COR_NORMAL)

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(FUNDO)
    ax.set_facecolor(FUNDO)

    largura = 0.85
    for i, (valor, cor) in enumerate(zip(valores, cores)):
        if valor <= 1e-9:
            continue  # barra de altura zero desenharia só o arredondamento
        raio = min(0.035, valor / 2)
        ax.add_patch(FancyBboxPatch(
            (i - largura / 2, 0), largura, valor,
            boxstyle=f"round,pad=0,rounding_size={raio}",
            linewidth=0, facecolor=cor, alpha=0.90,
        ))

    ax.set_xlim(-0.7, len(valores) - 0.3)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Partidas ordenadas pelo grau de anomalia", fontsize=12, labelpad=12, color=TEXTO_EIXO)
    ax.set_ylabel("Score de anomalia", fontsize=12, labelpad=12, color=TEXTO_EIXO)
    ax.set_title(titulo, fontsize=16, fontweight="bold", color=TEXTO_TITULO, pad=20)

    legenda = [
        Patch(facecolor=COR_INVESTIGADA, label="Partidas investigadas"),
        Patch(facecolor=COR_NORMAL, label="Partidas não investigadas"),
    ]

    # Limiar binário (percentil do treino), se cair dentro da faixa do teste
    if limiar is not None and s_max != s_min:
        lim_norm = (limiar - s_min) / (s_max - s_min)
        if 0 <= lim_norm <= 1:
            ax.axhline(lim_norm, color=TEXTO_EIXO, linestyle=":", linewidth=1.2)
            legenda.append(Line2D([0], [0], color=TEXTO_EIXO, linestyle=":", label="Limiar (treino)"))

    ax.legend(handles=legenda, loc="upper right", frameon=False, fontsize=10)

    ticks = np.arange(0, 1.1, 0.2)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:.1f}" for v in ticks], color=TEXTO_TICK)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35, color=GRADE)
    ax.set_axisbelow(True)
    for lado in ["top", "right", "left"]:
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(BORDA)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", length=0, pad=8)

    plt.tight_layout()
    fig.savefig(caminho, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------
# 2. AUC com IC 95% por cenário
# ------------------------------------------------------------------

def grafico_auc_comparacao(df_mw, rotulos_cenarios, caminho, dpi=300):
    modelos = list(dict.fromkeys(df_mw["modelo"]))
    cenarios = list(rotulos_cenarios)
    x = np.arange(len(cenarios))
    desloc = np.linspace(-0.22, 0.22, len(modelos)) if len(modelos) > 1 else [0]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.patch.set_facecolor(FUNDO)
    _estilo_eixo(ax)

    for i, m in enumerate(modelos):
        sub = df_mw[df_mw["modelo"] == m].set_index("cenario").reindex(cenarios)
        auc = sub["auc_roc"].to_numpy()
        err = np.vstack([auc - sub["auc_ic95_inf"].to_numpy(), sub["auc_ic95_sup"].to_numpy() - auc])
        ax.errorbar(
            x + desloc[i], auc, yerr=err, fmt=MARCADORES_MODELOS.get(m, "o"),
            color=_cor_modelo(m, i), ecolor=_cor_modelo(m, i), elinewidth=2, capsize=4,
            markersize=8, markeredgecolor=FUNDO, markeredgewidth=1.5, label=m,
        )

    ax.axhline(0.5, color=GRADE, linestyle="--", linewidth=1)
    ax.text(len(cenarios) - 0.5, 0.505, "acaso", color=TEXTO_TICK, fontsize=9, ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Cenário {rotulos_cenarios[c]}" for c in cenarios], color=TEXTO_TICK)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUC-ROC (IC 95% bootstrap)", fontsize=12, color=TEXTO_EIXO, labelpad=10)
    ax.set_title("AUC-ROC por modelo e cenário", fontsize=15, fontweight="bold", color=TEXTO_TITULO, pad=16)
    ax.legend(frameon=False, loc="lower left", ncol=len(modelos))
    plt.tight_layout()
    fig.savefig(caminho, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------
# 3. Curvas ROC (um painel por cenário)
# ------------------------------------------------------------------

def grafico_curvas_roc(scores, modelos, rotulos_cenarios, caminho, dpi=300):
    cenarios = list(rotulos_cenarios)
    fig, axes = plt.subplots(1, len(cenarios), figsize=(4.2 * len(cenarios), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(FUNDO)

    for ax, c in zip(axes, cenarios):
        _estilo_eixo(ax)
        ax.plot([0, 1], [0, 1], color=GRADE, linestyle="--", linewidth=1)
        for i, m in enumerate(modelos):
            y, s = scores[(m, c)]
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, color=_cor_modelo(m, i), linewidth=2, label=m)
        ax.set_title(f"Cenário {rotulos_cenarios[c]}", fontsize=12, fontweight="bold", color=TEXTO_TITULO)
        ax.set_xlabel("Taxa de falsos positivos", color=TEXTO_EIXO)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Taxa de verdadeiros positivos", color=TEXTO_EIXO)
    axes[-1].legend(frameon=False, loc="lower right")
    plt.tight_layout()
    fig.savefig(caminho, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------
# 4. Sensibilidade
# ------------------------------------------------------------------

def grafico_sensibilidade(df, modelo, parametro, metricas, rotulos_cenarios,
                          valor_padrao, titulo_modelo, caminho, dpi=300):
    sub = df[(df["modelo"] == modelo) & (df["parametro"] == parametro)]
    if sub.empty:
        return
    cenarios = [c for c in rotulos_cenarios if c in set(sub["cenario"])]
    valores = sorted(sub["valor"].astype(float).unique())
    usar_log = min(valores) > 0 and max(valores) / min(valores) >= 20

    fig, axes = plt.subplots(1, len(metricas), figsize=(4.3 * len(metricas), 4.3))
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(FUNDO)

    for ax, met in zip(axes, metricas):
        _estilo_eixo(ax)
        for j, c in enumerate(cenarios):
            d = sub[sub["cenario"] == c].assign(valor=lambda t: t["valor"].astype(float)).sort_values("valor")
            ax.plot(
                d["valor"], d[met], color=CORES_CENARIOS[j % 4], linewidth=2,
                marker=MARCADORES_CENARIOS[j % 4], markersize=6,
                markeredgecolor=FUNDO, markeredgewidth=1.2, label=f"Cenário {rotulos_cenarios[c]}",
            )
        if valor_padrao is not None:
            ax.axvline(float(valor_padrao), color=TEXTO_EIXO, linestyle=":", linewidth=1.2)
        if met == "auc_roc":
            ax.axhline(0.5, color=GRADE, linestyle="--", linewidth=1)
        if usar_log:
            ax.set_xscale("log")
            ax.set_xticks(valores)
            ax.set_xticklabels([f"{v:g}" for v in valores], rotation=45)
            ax.minorticks_off()
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(parametro, color=TEXTO_EIXO)
        ax.set_title(rotulo_metrica(met), fontsize=12, fontweight="bold", color=TEXTO_TITULO)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=TEXTO_EIXO, linestyle=":", label="Valor padrão"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Sensibilidade · {titulo_modelo} · {parametro}", fontsize=15,
                 fontweight="bold", color=TEXTO_TITULO)
    plt.tight_layout()
    fig.savefig(caminho, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
