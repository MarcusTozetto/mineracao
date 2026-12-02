"""
Análise de sensibilidade dos hiperparâmetros (one-at-a-time).

Para cada modelo e hiperparâmetro, varia um valor por vez em torno do padrão
(os demais ficam no padrão), em todos os cenários, e registra AUC-ROC,
average precision, precision@k, recall@k e tempo.

Resumo por (modelo, parâmetro, cenário, métrica): valor no padrão, mínimo,
máximo, amplitude, desvio-padrão e o valor do hiperparâmetro que deu o máximo.
Amplitude pequena = modelo robusto à escolha do hiperparâmetro.

ATENÇÃO (para o artigo): os rótulos do teste são usados aqui só para
DESCREVER a sensibilidade. Escolher o melhor valor desta grade e reportá-lo
como resultado seria tuning no teste (vazamento).
"""

import time

import numpy as np
import pandas as pd

from src.deteccao.metricas import calcular_metricas
from src.deteccao.modelos import criar_detector


def executar_sensibilidade(dados_cenarios, cfg):
    linhas = []
    for modelo, grade in cfg.SENSIBILIDADE.items():
        if modelo not in cfg.HIPERPARAMETROS:
            continue
        padrao = cfg.HIPERPARAMETROS[modelo]
        for parametro, valores in grade.items():
            print(f"  {modelo}.{parametro}: {valores}")
            for valor in valores:
                params = {**padrao, parametro: valor}
                if parametro == "gamma_fator":
                    params.pop("gamma", None)
                for nome_c, dc in dados_cenarios.items():
                    linha = {"modelo": modelo, "parametro": parametro, "valor": valor, "cenario": nome_c}
                    try:
                        det = criar_detector(modelo, params, cfg)
                        t0 = time.perf_counter()
                        det.ajustar(dc.X_treino)
                        score = det.pontuar(dc.X_teste)
                        linha["tempo_total_s"] = time.perf_counter() - t0
                        linha.update(calcular_metricas(dc.y_teste, score, cfg.K_LISTA, cfg.SEED))
                        linha["status"] = "ok"
                    except Exception as e:  # ex.: k maior que nº de pontos únicos
                        linha["status"] = f"falhou: {e}"
                    linhas.append(linha)
    return pd.DataFrame(linhas)


def resumir_sensibilidade(df, cfg):
    ok = df[df["status"] == "ok"].copy()
    metricas = [c for c in ok.columns if c in ("auc_roc", "average_precision")
                or c.startswith("precision_at_") or c.startswith("recall_at_")]
    linhas = []
    for (modelo, parametro, cenario), g in ok.groupby(["modelo", "parametro", "cenario"], sort=False):
        padrao = cfg.VALOR_PADRAO_SENSIBILIDADE.get((modelo, parametro))
        g = g.assign(valor_f=g["valor"].astype(float))
        no_padrao = g[np.isclose(g["valor_f"], float(padrao))] if padrao is not None else g.iloc[0:0]
        for met in metricas:
            v = g[met]
            linhas.append({
                "modelo": modelo,
                "parametro": parametro,
                "cenario": cenario,
                "metrica": met,
                "valor_padrao_hiperparametro": padrao,
                "metrica_no_padrao": no_padrao[met].iloc[0] if len(no_padrao) else np.nan,
                "minimo": v.min(),
                "maximo": v.max(),
                "amplitude": v.max() - v.min(),
                "desvio_padrao": v.std(ddof=1),
                "hiperparametro_no_maximo": g.loc[v.idxmax(), "valor"],
                "hiperparametro_no_minimo": g.loc[v.idxmin(), "valor"],
            })
    resumo = pd.DataFrame(linhas)

    # Média da amplitude entre cenários -> ranking de qual hiperparâmetro mais importa
    agregado = (
        resumo.groupby(["modelo", "parametro", "metrica"], sort=False)
        .agg(amplitude_media=("amplitude", "mean"), amplitude_max=("amplitude", "max"),
             desvio_padrao_medio=("desvio_padrao", "mean"))
        .reset_index()
    )
    return resumo, agregado
