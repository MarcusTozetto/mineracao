"""Protocolo comum da comparação de imputação.

Reúne o que precisa ser idêntico entre os métodos para que a comparação seja
justa: a base, os folds, as máscaras de ausência, as métricas e o laço do
experimento. Cada script de método só diz como montar e ajustar o imputador.

Validação temporal (walk-forward, janela expansiva)
---------------------------------------------------
As partidas são divididas por temporada, sempre respeitando a ordem do tempo:

    fold  treino           validação  teste
    1     05/06 – 13/14    14/15      15/16
    2     05/06 – 14/15    15/16      16/17
    ...
    10    05/06 – 22/23    23/24      24/25

- treino: o imputador aprende só com temporadas passadas;
- validação: escolhe os hiperparâmetros de cada método (a grade de cada script);
- teste: mede o erro do modelo escolhido, numa temporada que ele nunca viu.

Ausência MNAR (missing not at random)
-------------------------------------
A chance de um valor sumir depende do próprio valor: valores altos somem mais.
Para cada variável, p(faltar) = sigmoide(INCLINACAO · z + a), em que z é o valor
padronizado e a é calibrado para que, em média, falte exatamente o percentual
pedido (10%, 20%, 30% ou 40%).
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import DADOS_PROCESSADOS, RESULTADOS_IMPUTACAO

COLUNAS = [
    "HTHG", "HTAG",
    "HS", "AS",
    "HST", "AST",
    "HF", "AF",
    "HC", "AC",
    "HY", "AY",
    "HR", "AR",
]

PERCENTUAIS = [0.10, 0.20, 0.30, 0.40]

# ---- validação temporal
TEMPORADA_INICIAL = "2005_06"   # primeira temporada usada no treino
N_FOLDS = 10                    # uma temporada de teste por fold: 15/16 a 24/25

# ---- mecanismo MNAR
MECANISMO = "MNAR"
INCLINACAO = 1.5   # quanto o valor pesa na chance de faltar (0 seria MCAR)


# ============================================================
# Base e folds
# ============================================================

def carregar_base():
    """Partidas com as 14 estatísticas completas, a partir de TEMPORADA_INICIAL."""
    df = pd.read_csv(DADOS_PROCESSADOS / "futebol_limpo.csv", low_memory=False)
    base = df[["Season", *COLUNAS]].dropna()
    base = base[base["Season"] >= TEMPORADA_INICIAL]
    return base.reset_index(drop=True)


def folds_temporais(base):
    """Gera (fold, temporada_teste, X_treino, X_validacao, X_teste)."""
    temporadas = sorted(base["Season"].unique())
    if len(temporadas) < N_FOLDS + 2:
        raise ValueError(f"Poucas temporadas ({len(temporadas)}) para {N_FOLDS} folds.")

    for fold, i_teste in enumerate(range(len(temporadas) - N_FOLDS, len(temporadas)), start=1):
        t_teste = temporadas[i_teste]
        t_validacao = temporadas[i_teste - 1]
        t_treino = temporadas[: i_teste - 1]

        X_treino = base.loc[base["Season"].isin(t_treino), COLUNAS]
        X_validacao = base.loc[base["Season"] == t_validacao, COLUNAS]
        X_teste = base.loc[base["Season"] == t_teste, COLUNAS]
        yield fold, t_teste, X_treino, X_validacao, X_teste


def descrever_folds(base):
    """Tabela com o recorte de cada fold (útil para o relatório)."""
    linhas = []
    for fold, t_teste, tr, va, te in folds_temporais(base):
        linhas.append({"fold": fold, "treino": f"{TEMPORADA_INICIAL} a {_anterior(base, t_teste, 2)}",
                       "validacao": _anterior(base, t_teste, 1), "teste": t_teste,
                       "n_treino": len(tr), "n_validacao": len(va), "n_teste": len(te)})
    return pd.DataFrame(linhas)


def _anterior(base, temporada, passos):
    temporadas = sorted(base["Season"].unique())
    return temporadas[temporadas.index(temporada) - passos]


# ============================================================
# Máscaras MNAR
# ============================================================

def semente(fold, percentual, conjunto):
    """Mesma semente para todos os métodos: mesmo fold e % = mesmas células escondidas."""
    deslocamento = {"teste": 42, "validacao": 7000, "treino": 1000}[conjunto]
    return deslocamento + fold * 100 + int(round(percentual * 100))


def _sigmoide(x):
    return 1.0 / (1.0 + np.exp(-x))


def _calibrar_intercepto(z, percentual):
    """Acha a tal que a média de sigmoide(INCLINACAO·z + a) seja o percentual (bisseção)."""
    baixo, alto = -50.0, 50.0
    for _ in range(100):
        meio = (baixo + alto) / 2
        if _sigmoide(INCLINACAO * z + meio).mean() < percentual:
            baixo = meio
        else:
            alto = meio
    return (baixo + alto) / 2


def probabilidades_mnar(X, percentual):
    """Matriz com a probabilidade de cada célula ficar ausente."""
    valores = np.asarray(X, dtype=float)
    media = valores.mean(axis=0)
    desvio = valores.std(axis=0)
    desvio[desvio == 0] = 1.0
    z = (valores - media) / desvio

    p = np.empty_like(z)
    for j in range(z.shape[1]):
        a = _calibrar_intercepto(z[:, j], percentual)
        p[:, j] = _sigmoide(INCLINACAO * z[:, j] + a)
    return p


def gerar_mascara(X, percentual, semente_mascara):
    """Máscara MNAR: True = valor escondido."""
    rng = np.random.default_rng(semente_mascara)
    p = probabilidades_mnar(X, percentual)
    return rng.random(p.shape) < p


# ============================================================
# Métricas
# ============================================================

def mae_mascarado(X_real, X_imputado, mascara):
    return mean_absolute_error(np.asarray(X_real)[mascara], np.asarray(X_imputado)[mascara])


def calcular_metricas(metodo, percentual, fold, X_teste, X_imputado, mascara,
                      tempo_fit, tempo_transform, extras=None):
    """Linhas de resultado: uma geral e uma por variável."""
    reais = np.asarray(X_teste)
    imputados = np.asarray(X_imputado)
    extras = extras or {}

    mse = mean_squared_error(reais[mascara], imputados[mascara])
    linhas = [{
        "metodo": metodo,
        "mecanismo": MECANISMO,
        "percentual": percentual * 100,
        "fold": fold,
        **extras,
        "variavel": "GERAL",
        "MAE": mean_absolute_error(reais[mascara], imputados[mascara]),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": np.nan,
        "tempo_fit": tempo_fit,
        "tempo_transform": tempo_transform,
        "tempo_total": tempo_fit + tempo_transform,
    }]

    for i, coluna in enumerate(COLUNAS):
        m = mascara[:, i]
        real, imp = reais[m, i], imputados[m, i]
        mse_col = mean_squared_error(real, imp)
        linhas.append({
            "metodo": metodo,
            "mecanismo": MECANISMO,
            "percentual": percentual * 100,
            "fold": fold,
            **extras,
            "variavel": coluna,
            "MAE": mean_absolute_error(real, imp),
            "MSE": mse_col,
            "RMSE": np.sqrt(mse_col),
            "R2": r2_score(real, imp),
            "tempo_fit": np.nan,
            "tempo_transform": np.nan,
            "tempo_total": np.nan,
        })
    return linhas


def salvar_resultados(resultados, nome):
    """Salva resultados completos, resumo geral e R² por variável."""
    df = pd.DataFrame(resultados)
    df.to_csv(RESULTADOS_IMPUTACAO / f"resultados_{nome}_kfold.csv", index=False)

    gerais = df[df["variavel"] == "GERAL"]
    resumo = gerais.groupby("percentual").agg(
        MAE_medio=("MAE", "mean"), MAE_desvio=("MAE", "std"),
        MSE_medio=("MSE", "mean"), MSE_desvio=("MSE", "std"),
        RMSE_medio=("RMSE", "mean"), RMSE_desvio=("RMSE", "std"),
        tempo_fit_medio=("tempo_fit", "mean"),
        tempo_transform_medio=("tempo_transform", "mean"),
        tempo_total_medio=("tempo_total", "mean"),
    )
    resumo.to_csv(RESULTADOS_IMPUTACAO / f"resumo_{nome}_kfold.csv")

    por_variavel = df[df["variavel"] != "GERAL"]
    resumo_r2 = por_variavel.groupby(["percentual", "variavel"]).agg(
        R2_medio=("R2", "mean"), R2_desvio=("R2", "std"),
    )
    resumo_r2.to_csv(RESULTADOS_IMPUTACAO / f"resumo_r2_{nome}_kfold.csv")
    return resumo


# ============================================================
# Laço do experimento (igual para todos os métodos)
# ============================================================

def _texto(parametros):
    return ", ".join(f"{k}={v}" for k, v in parametros.items()) or "padrão"


def rodar_experimento(metodo, nome_arquivo, ajustar, grade=None, ajuste_por_percentual=False):
    """Roda a validação temporal de um método.

    ajustar(X_treino, parametros, percentual, fold) -> objeto com .transform(X)
        Recebe o treino SEM ausência; métodos que precisam treinar com ausência
        (GAIN) usam ajuste_por_percentual=True e mascaram o treino lá dentro.
    grade: lista de dicionários de hiperparâmetros; a validação escolhe um
        por fold e percentual (menor MAE na temporada de validação).
    """
    grade = grade or [{}]
    base = carregar_base()
    print(f"Base: {base.shape[0]} partidas, temporadas {base['Season'].min()} a {base['Season'].max()}")
    print(descrever_folds(base).to_string(index=False))

    resultados = []
    for fold, t_teste, X_treino, X_val, X_teste in folds_temporais(base):
        print(f"\n{'=' * 60}\n{metodo} | fold {fold} | teste {t_teste} "
              f"(treino {len(X_treino)}, validação {len(X_val)}, teste {len(X_teste)})\n{'=' * 60}")

        mascaras_val = {p: gerar_mascara(X_val, p, semente(fold, p, "validacao")) for p in PERCENTUAIS}
        mascaras_teste = {p: gerar_mascara(X_teste, p, semente(fold, p, "teste")) for p in PERCENTUAIS}
        melhor = {p: None for p in PERCENTUAIS}   # (mae_val, parametros, X_imputado, tempos)

        for parametros in grade:
            modelo, tempo_fit = None, None
            for p in PERCENTUAIS:
                if modelo is None or ajuste_por_percentual:
                    inicio = time.perf_counter()
                    modelo = ajustar(X_treino, parametros, p, fold)
                    tempo_fit = time.perf_counter() - inicio

                X_val_imp = modelo.transform(X_val.mask(mascaras_val[p]))
                mae_val = mae_mascarado(X_val, X_val_imp, mascaras_val[p])

                inicio = time.perf_counter()
                X_teste_imp = modelo.transform(X_teste.mask(mascaras_teste[p]))
                tempo_transform = time.perf_counter() - inicio

                print(f"  {_texto(parametros):<35} {p:.0%}  MAE validação {mae_val:.4f}")
                if melhor[p] is None or mae_val < melhor[p][0]:
                    melhor[p] = (mae_val, parametros, X_teste_imp, tempo_fit, tempo_transform)
            del modelo

        for p in PERCENTUAIS:
            mae_val, parametros, X_teste_imp, tempo_fit, tempo_transform = melhor[p]
            extras = {"temporada_teste": t_teste, "parametros": _texto(parametros),
                      "MAE_validacao": mae_val}
            linhas = calcular_metricas(metodo, p, fold, X_teste, X_teste_imp, mascaras_teste[p],
                                       tempo_fit, tempo_transform, extras)
            resultados += linhas
            print(f"→ {p:.0%}: escolhido {_texto(parametros)} | MAE teste {linhas[0]['MAE']:.4f}")

    resumo = salvar_resultados(resultados, nome_arquivo)
    print(f"\n===== RESUMO {metodo} | validação temporal, {N_FOLDS} folds, {MECANISMO} =====")
    print(resumo)
    return resumo
