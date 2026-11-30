"""MissForest: imputação iterativa com Random Forest em cada variável.

A temporada de validação escolhe a profundidade máxima das árvores.
"""
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from src.imputacao.protocolo import rodar_experimento

GRADE = [{"max_depth": 10}, {"max_depth": 20}]


def ajustar(X_treino, parametros, percentual, fold):
    floresta = RandomForestRegressor(
        n_estimators=100,
        max_features="sqrt",
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=17,
        n_jobs=-1,
        **parametros,
    )
    return IterativeImputer(
        estimator=floresta,
        max_iter=5,
        n_nearest_features=20,
        random_state=17,
    ).fit(X_treino)


rodar_experimento("MissForest", "missforest", ajustar, GRADE)
