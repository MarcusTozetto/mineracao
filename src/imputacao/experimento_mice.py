"""MICE (imputação múltipla por equações encadeadas) com o IterativeImputer.

A temporada de validação escolhe o número de iterações.
"""
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from src.imputacao.protocolo import rodar_experimento

GRADE = [{"max_iter": 5}, {"max_iter": 10}]


def ajustar(X_treino, parametros, percentual, fold):
    return IterativeImputer(
        random_state=17,
        tol=1e-2,
        initial_strategy="mean",
        imputation_order="random",
        **parametros,
    ).fit(X_treino)


rodar_experimento("MICE", "mice", ajustar, GRADE)
