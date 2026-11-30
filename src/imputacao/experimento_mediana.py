"""Linha de base: imputação pela mediana de cada variável no treino.

Serve de referência mínima: um método só vale a pena se for melhor que isto.
Não tem hiperparâmetro, então a temporada de validação não escolhe nada.
"""
from sklearn.impute import SimpleImputer

from src.imputacao.protocolo import rodar_experimento


def ajustar(X_treino, parametros, percentual, fold):
    return SimpleImputer(strategy="median").fit(X_treino)


rodar_experimento("Mediana", "mediana", ajustar)
