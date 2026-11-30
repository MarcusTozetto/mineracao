"""GAIN: imputação com redes adversariais generativas.

Diferente dos outros métodos, o GAIN precisa treinar com valores ausentes. Por
isso o treino também recebe uma máscara MNAR, com o mesmo percentual do teste
(semente própria, para não coincidir com as células do teste).
A temporada de validação escolhe o peso alpha da perda de reconstrução.
"""
import numpy as np

from src.imputacao.gain_imputer import GainImputer
from src.imputacao.protocolo import gerar_mascara, rodar_experimento, semente

GRADE = [{"alpha": 10}, {"alpha": 50}]
ITERACOES = 2000


class _Adaptador:
    """Deixa o GAIN com a mesma interface dos imputadores do scikit-learn."""

    def __init__(self, modelo):
        self.modelo = modelo

    def transform(self, X):
        return self.modelo.transform(np.asarray(X, dtype=float))


def ajustar(X_treino, parametros, percentual, fold):
    mascara = gerar_mascara(X_treino, percentual, semente(fold, percentual, "treino"))
    modelo = GainImputer(
        batch_size=128,
        hint_rate=0.7,
        iterations=ITERACOES,
        random_state=17,
        **parametros,
    )
    modelo.fit(X_treino.mask(mascara).to_numpy())
    return _Adaptador(modelo)


rodar_experimento("GAIN", "gain", ajustar, GRADE, ajuste_por_percentual=True)
