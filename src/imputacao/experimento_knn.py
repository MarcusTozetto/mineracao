"""KNN: cada valor ausente recebe a média dos k vizinhos mais próximos no treino.

A temporada de validação escolhe o número de vizinhos.
"""
from sklearn.impute import KNNImputer

from src.imputacao.protocolo import rodar_experimento

GRADE = [{"n_neighbors": 5}, {"n_neighbors": 10}, {"n_neighbors": 20}]


def ajustar(X_treino, parametros, percentual, fold):
    return KNNImputer(weights="uniform", **parametros).fit(X_treino)


rodar_experimento("KNN", "knn", ajustar, GRADE)
