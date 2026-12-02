"""
Comparação estatística entre modelos.

1) Wilcoxon signed-rank pareado POR CENÁRIO (Demšar, 2006): para cada métrica
   e cada par de modelos, os pares são (métrica do modelo A, métrica do modelo B)
   em cada cenário.

   ATENÇÃO: com 4 cenários, o menor p-valor bilateral exato possível é
   2/2^4 = 0.125. Ou seja, o Wilcoxon NÃO consegue rejeitar H0 a 5% com
   n = 4, mesmo que um modelo vença em todos os cenários. A coluna
   'p_minimo_possivel' deixa isso explícito para o artigo.

   Com 3+ modelos, também é feito o teste de Friedman (global) por métrica,
   seguido do Wilcoxon par a par com correção de Holm (Demšar, 2006;
   Benavoli et al., 2016).

2) Bootstrap pareado DENTRO de cada cenário (complemento): reamostra as
   partidas do teste (estratificado por classe), calcula a métrica dos dois
   modelos NA MESMA reamostra e obtém IC 95% e p-valor da diferença A - B.
   É o que permite afirmar diferença em cada cenário individualmente.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from src.deteccao.metricas import calcular_metricas, holm

METRICAS_MENOR_MELHOR = {"tempo_ajuste_s", "tempo_pontuacao_s", "tempo_total_s"}


def wilcoxon_entre_modelos(df_metricas, metricas, cfg):
    modelos = sorted(df_metricas["modelo"].unique())
    linhas = []
    for metrica in metricas:
        if metrica not in df_metricas.columns:
            continue
        tabela = df_metricas.pivot(index="cenario", columns="modelo", values=metrica)
        menor_melhor = metrica in METRICAS_MENOR_MELHOR
        for a, b in combinations(modelos, 2):
            pares = tabela[[a, b]].dropna()
            x, y = pares[a].to_numpy(), pares[b].to_numpy()
            d = x - y
            n_nz = int(np.sum(np.abs(d) > 1e-12))

            if n_nz == 0:
                estat, p = np.nan, 1.0
            else:
                try:
                    res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
                    estat, p = float(res.statistic), float(res.pvalue)
                except ValueError:
                    estat, p = np.nan, np.nan

            vit_a = int(np.sum(d < 0)) if menor_melhor else int(np.sum(d > 0))
            vit_b = int(np.sum(d > 0)) if menor_melhor else int(np.sum(d < 0))

            linhas.append({
                "metrica": metrica,
                "sentido": "menor é melhor" if menor_melhor else "maior é melhor",
                "modelo_a": a,
                "modelo_b": b,
                "n_cenarios": len(d),
                "media_a": x.mean(),
                "media_b": y.mean(),
                "mediana_diferenca_a_menos_b": np.median(d),
                "vitorias_a": vit_a,
                "vitorias_b": vit_b,
                "empates": len(d) - vit_a - vit_b,
                "estatistica_W": estat,
                "p_valor": p,
                "p_minimo_possivel": 2 / 2 ** n_nz if n_nz > 0 else 1.0,
            })

    df = pd.DataFrame(linhas)
    if df.empty:
        return df
    # Holm entre os pares de modelos, dentro de cada métrica
    df["p_valor_holm"] = df.groupby("metrica")["p_valor"].transform(lambda s: holm(s.to_numpy()))
    df["significativo"] = df["p_valor_holm"] < cfg.ALFA
    df["teste_tem_poder"] = df["p_minimo_possivel"] < cfg.ALFA
    return df


def friedman_entre_modelos(df_metricas, metricas, cfg):
    modelos = sorted(df_metricas["modelo"].unique())
    if len(modelos) < 3:
        return pd.DataFrame()
    linhas = []
    for metrica in metricas:
        if metrica not in df_metricas.columns:
            continue
        tabela = df_metricas.pivot(index="cenario", columns="modelo", values=metrica)[modelos].dropna()
        menor_melhor = metrica in METRICAS_MENOR_MELHOR
        # posto médio (1 = melhor)
        postos = tabela.rank(axis=1, ascending=menor_melhor).mean()
        try:
            estat, p = friedmanchisquare(*[tabela[m].to_numpy() for m in modelos])
        except ValueError:
            estat, p = np.nan, np.nan
        if np.isnan(p) and tabela.nunique(axis=1).eq(1).all():
            p = 1.0
        linha = {"metrica": metrica, "n_cenarios": len(tabela), "n_modelos": len(modelos),
                 "chi2_friedman": estat, "p_valor": p}
        for m in modelos:
            linha[f"posto_medio_{m}"] = postos[m]
        linhas.append(linha)
    df = pd.DataFrame(linhas)
    df["significativo"] = df["p_valor"] < cfg.ALFA
    return df


def bootstrap_pareado(scores, cenarios, modelos, cfg):
    """scores: dict {(modelo, cenario): (y, score)}."""
    linhas = []
    B = cfg.N_BOOTSTRAP_PAREADO
    for cenario in cenarios:
        y = scores[(modelos[0], cenario)][0]
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        rng = np.random.default_rng(cfg.SEED)

        observado = {m: calcular_metricas(y, scores[(m, cenario)][1], cfg.K_LISTA, cfg.SEED) for m in modelos}
        nomes_metricas = list(observado[modelos[0]].keys())
        boot = {m: {k: np.empty(B) for k in nomes_metricas} for m in modelos}

        for b in range(B):
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            semente = int(rng.integers(1 << 31))
            for m in modelos:
                res = calcular_metricas(y[idx], scores[(m, cenario)][1][idx], cfg.K_LISTA, semente)
                for k, v in res.items():
                    boot[m][k][b] = v

        for a, bm in combinations(modelos, 2):
            for metrica in nomes_metricas:
                diff = boot[a][metrica] - boot[bm][metrica]
                p = 2 * min(np.mean(diff <= 0), np.mean(diff >= 0))
                linhas.append({
                    "cenario": cenario,
                    "metrica": metrica,
                    "modelo_a": a,
                    "modelo_b": bm,
                    "valor_a": observado[a][metrica],
                    "valor_b": observado[bm][metrica],
                    "diferenca_a_menos_b": observado[a][metrica] - observado[bm][metrica],
                    "ic95_inf": np.percentile(diff, 2.5),
                    "ic95_sup": np.percentile(diff, 97.5),
                    "p_bootstrap": min(1.0, p),
                })

    df = pd.DataFrame(linhas)
    df["p_bootstrap_holm"] = df.groupby(["metrica", "modelo_a", "modelo_b"])["p_bootstrap"].transform(
        lambda s: holm(s.to_numpy())
    )
    df["significativo"] = df["p_bootstrap_holm"] < cfg.ALFA
    return df
