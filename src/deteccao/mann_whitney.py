"""
Teste de Mann-Whitney por cenário e modelo: o score separa partidas
investigadas das normais?

H0: as distribuições de score dos dois grupos são iguais.
H1 (unilateral): investigadas tendem a ter score MAIOR.

Também reporta: KS, AUC (= U / (n1*n0)) com IC 95% bootstrap estratificado,
delta de Cliff (= 2*AUC - 1), teste de permutação da AUC e p-valor ajustado
por Holm sobre todos os testes (modelos x cenários).
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, rankdata

from src.deteccao.metricas import auc_em_lote, holm


def magnitude_cliff(delta):
    # Limiares de Romano et al. (2006)
    d = abs(delta)
    if d < 0.147:
        return "desprezível"
    if d < 0.33:
        return "pequeno"
    if d < 0.474:
        return "médio"
    return "grande"


def testar_cenario(score, y, cfg):
    score = np.asarray(score, dtype=float)
    y = np.asarray(y).astype(int)
    inv, nor = score[y == 1], score[y == 0]
    n1, n0 = len(inv), len(nor)
    if n1 < 2 or n0 < 2:
        raise ValueError(f"Grupos pequenos demais (investigadas={n1}, normais={n0}).")

    u, p_uni = mannwhitneyu(inv, nor, alternative="greater")
    _, p_bi = mannwhitneyu(inv, nor, alternative="two-sided")
    d_ks, p_ks = ks_2samp(inv, nor)

    auc = u / (n1 * n0)
    cliff = 2 * auc - 1

    # IC 95% bootstrap estratificado da AUC
    rng = np.random.default_rng(cfg.SEED)
    B = cfg.N_BOOTSTRAP
    aucs_boot = auc_em_lote(
        inv[rng.integers(0, n1, size=(B, n1))],
        nor[rng.integers(0, n0, size=(B, n0))],
    )
    ic_inf, ic_sup = np.percentile(aucs_boot, [2.5, 97.5])

    # Permutação dos rótulos (unilateral)
    rng = np.random.default_rng(cfg.SEED)
    postos = rankdata(score)
    n = len(score)
    P = cfg.N_PERMUTACOES
    idx = rng.permuted(np.tile(np.arange(n), (P, 1)), axis=1)[:, :n1]
    aucs_perm = (postos[idx].sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    p_perm = (np.sum(aucs_perm >= auc - 1e-12) + 1) / (P + 1)

    return {
        "n_investigadas": n1,
        "n_normais": n0,
        "mediana_investigadas": np.median(inv),
        "mediana_normais": np.median(nor),
        "media_investigadas": inv.mean(),
        "media_normais": nor.mean(),
        "desvio_investigadas": inv.std(ddof=1),
        "desvio_normais": nor.std(ddof=1),
        "U": u,
        "p_unilateral": p_uni,
        "p_bilateral": p_bi,
        "ks_D": d_ks,
        "ks_p": p_ks,
        "auc_roc": auc,
        "auc_ic95_inf": ic_inf,
        "auc_ic95_sup": ic_sup,
        "cliff_delta": cliff,
        "magnitude_efeito": magnitude_cliff(cliff),
        "p_permutacao": p_perm,
    }


def executar_mann_whitney(scores, cfg):
    """scores: dict {(modelo, cenario): (y, score)} -> DataFrame."""
    linhas = []
    for (modelo, cenario), (y, score) in scores.items():
        linha = {"modelo": modelo, "cenario": cenario}
        linha.update(testar_cenario(score, y, cfg))
        linhas.append(linha)

    df = pd.DataFrame(linhas)
    df["p_unilateral_holm"] = holm(df["p_unilateral"].to_numpy())
    df["significativo_holm"] = df["p_unilateral_holm"] < cfg.ALFA
    df["conclusao"] = np.where(
        df["significativo_holm"],
        "investigadas têm score maior (separa os grupos)",
        "sem evidência de separação",
    )
    return df
