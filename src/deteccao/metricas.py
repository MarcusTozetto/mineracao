"""
Métricas de ranqueamento e utilitários estatísticos.

- precision@k = investigadas entre as k partidas de maior score / k
- recall@k    = investigadas entre as k partidas de maior score / total de investigadas
- AUC-ROC     = P(score de uma investigada > score de uma normal)
- average_precision (AUC-PR) — complementar, sensível à proporção de positivos

Empates de score são desfeitos ao acaso (semente fixa) para que a ordem das
linhas no CSV nunca influencie precision@k / recall@k.
"""

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


def ordem_decrescente(score, rng):
    """Índices do maior para o menor score, com desempate aleatório."""
    return np.lexsort((rng.random(len(score)), -np.asarray(score)))


def precision_recall_at_k(y, score, k, rng=None, ordem=None):
    y = np.asarray(y)
    if ordem is None:
        ordem = ordem_decrescente(score, rng or np.random.default_rng(0))
    k = min(k, len(y))
    acertos = y[ordem[:k]].sum()
    n_pos = y.sum()
    return acertos / k, (acertos / n_pos if n_pos > 0 else np.nan)


def calcular_metricas(y, score, k_lista, seed=42):
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    ordem = ordem_decrescente(score, rng)

    m = {
        "auc_roc": roc_auc_score(y, score),
        "average_precision": average_precision_score(y, score),
    }
    for k in k_lista:
        p, r = precision_recall_at_k(y, score, k, ordem=ordem)
        m[f"precision_at_{k}"] = p
        m[f"recall_at_{k}"] = r
    return m


def metricas_limiar(y, score, limiar):
    """Desempenho do rótulo binário (score >= limiar -> anomalia)."""
    y = np.asarray(y)
    pred = np.asarray(score) >= limiar
    tp = int((pred & (y == 1)).sum())
    n_pred = int(pred.sum())
    return {
        "limiar_score": limiar,
        "n_sinalizadas_teste": n_pred,
        "precision_limiar": tp / n_pred if n_pred > 0 else np.nan,
        "recall_limiar": tp / y.sum() if y.sum() > 0 else np.nan,
    }


def auc_em_lote(pos, neg):
    """AUC vetorizada (via postos) para B reamostragens: pos (B, n1), neg (B, n0)."""
    n1, n0 = pos.shape[1], neg.shape[1]
    postos = rankdata(np.concatenate([pos, neg], axis=1), axis=1)
    return (postos[:, :n1].sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def holm(p_valores):
    """Correção de Holm-Bonferroni (Holm, 1979). Aceita NaN."""
    p = np.asarray(p_valores, dtype=float)
    ajust = np.full_like(p, np.nan)
    validos = np.where(~np.isnan(p))[0]
    m = len(validos)
    if m == 0:
        return ajust
    ordem = validos[np.argsort(p[validos])]
    acumulado = 0.0
    for i, idx in enumerate(ordem):
        acumulado = max(acumulado, min(1.0, (m - i) * p[idx]))
        ajust[idx] = acumulado
    return ajust
