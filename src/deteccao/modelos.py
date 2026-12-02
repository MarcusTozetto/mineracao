"""
Detectores de anomalia com interface comum.

Convenção: score MAIOR = partida MAIS anômala, para todos os modelos.

Para incluir um novo modelo, crie uma classe com
ajustar / pontuar / pontuar_treino / info, registre em MODELOS e adicione os
hiperparâmetros em config.HIPERPARAMETROS (e, se quiser, em config.SENSIBILIDADE).
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


class DetectorLOF:
    """LOF com remoção de pontos duplicados (evita lrd infinito)."""

    def __init__(self, n_neighbors=20, metric="euclidean", casas_decimais_dedup=6, n_jobs=1, **_):
        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.casas = casas_decimais_dedup
        self.n_jobs = n_jobs

    def ajustar(self, X):
        _, idx_unicos, inverso = np.unique(
            np.round(X, self.casas), axis=0, return_index=True, return_inverse=True
        )
        self._inverso = inverso.ravel()
        X_unico = X[idx_unicos]
        if self.n_neighbors >= len(X_unico):
            raise ValueError(
                f"n_neighbors={self.n_neighbors} >= nº de pontos únicos no treino ({len(X_unico)})."
            )
        # novelty=True: permite pontuar o teste; negative_outlier_factor_ dá o score do treino
        self.modelo_ = LocalOutlierFactor(
            n_neighbors=self.n_neighbors, metric=self.metric, novelty=True, n_jobs=self.n_jobs
        ).fit(X_unico)
        self.n_unicos_ = len(X_unico)
        return self

    def pontuar(self, X):
        return -self.modelo_.score_samples(X)

    def pontuar_treino(self):
        return -self.modelo_.negative_outlier_factor_[self._inverso]

    def info(self):
        return {"n_pontos_unicos_treino": self.n_unicos_}


class DetectorOCSVM:
    """One-Class SVM. gamma_fator (opcional) multiplica o gamma 'scale'."""

    def __init__(self, kernel="rbf", nu=0.5, gamma="scale", gamma_fator=None,
                 cache_size=2000, tol=1e-3, max_amostras=None, seed=42, **_):
        self.kernel = kernel
        self.nu = float(nu)
        self.gamma = gamma
        self.gamma_fator = gamma_fator
        self.cache_size = cache_size
        self.tol = tol
        self.max_amostras = max_amostras
        self.seed = seed

    def _gamma_scale(self, X):
        var = X.var()
        return 1.0 / (X.shape[1] * var) if var > 0 else 1.0

    def ajustar(self, X):
        if self.gamma_fator is not None:
            gamma = float(self.gamma_fator) * self._gamma_scale(X)
        elif self.gamma == "scale":
            gamma = self._gamma_scale(X)
        else:
            gamma = self.gamma
        self.gamma_efetivo_ = gamma

        X_fit = X
        if self.max_amostras is not None and len(X) > self.max_amostras:
            rng = np.random.default_rng(self.seed)
            X_fit = X[rng.choice(len(X), self.max_amostras, replace=False)]

        self.modelo_ = OneClassSVM(
            kernel=self.kernel, nu=self.nu, gamma=gamma,
            cache_size=self.cache_size, tol=self.tol,
        ).fit(X_fit)
        self._X_treino = X
        self.n_ajuste_ = len(X_fit)
        return self

    def pontuar(self, X):
        return -self.modelo_.score_samples(X)

    def pontuar_treino(self):
        return self.pontuar(self._X_treino)

    def info(self):
        n_sv = self.modelo_.support_vectors_.shape[0]
        return {
            "gamma_efetivo": self.gamma_efetivo_,
            "n_vetores_suporte": n_sv,
            "prop_vetores_suporte": n_sv / self.n_ajuste_,
        }


class DetectorIF:
    """Isolation Forest (Liu, Ting & Zhou, 2008)."""

    def __init__(self, n_estimators=100, max_samples=256, max_features=1.0,
                 seed=42, n_jobs=1, **_):
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.max_features = float(max_features)
        self.seed = seed
        self.n_jobs = n_jobs

    def ajustar(self, X):
        ms = self.max_samples
        if isinstance(ms, (int, np.integer)) and ms > len(X):
            ms = len(X)  # psi não pode passar do tamanho do treino
        self.max_samples_efetivo_ = ms
        self.modelo_ = IsolationForest(
            n_estimators=self.n_estimators, max_samples=ms,
            max_features=self.max_features, contamination="auto",
            random_state=self.seed, n_jobs=self.n_jobs,
        ).fit(X)
        self._X_treino = X
        return self

    def pontuar(self, X):
        return -self.modelo_.score_samples(X)

    def pontuar_treino(self):
        return self.pontuar(self._X_treino)

    def info(self):
        return {"max_samples_efetivo": self.max_samples_efetivo_}


MODELOS = {
    "LOF": DetectorLOF,
    "OCSVM": DetectorOCSVM,
    "IF": DetectorIF,
}


def criar_detector(nome, params, cfg):
    if nome not in MODELOS:
        raise ValueError(f"Modelo desconhecido: {nome}. Disponíveis: {list(MODELOS)}")
    extras = {
        "casas_decimais_dedup": cfg.CASAS_DECIMAIS_DEDUP,
        "n_jobs": cfg.N_JOBS,
        "max_amostras": cfg.MAX_AMOSTRAS_OCSVM,
        "seed": cfg.SEED,
    }
    return MODELOS[nome](**{**extras, **params})
