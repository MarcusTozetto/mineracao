"""
Leitura das bases e pré-processamento (imputação, Yeo-Johnson, PCA).

O pré-processamento é ajustado SOMENTE no treino de cada cenário e aplicado ao
teste, e é o MESMO para todos os modelos -> a comparação entre modelos isola o
efeito do detector.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer


@dataclass
class DadosCenario:
    nome: str
    rotulo: str
    teste: pd.DataFrame            # base de teste original (para salvar com o score)
    X_treino: np.ndarray           # espaço PCA
    X_teste: np.ndarray
    y_teste: np.ndarray            # 1 = investigada, 0 = normal
    features_usadas: list = field(default_factory=list)
    n_treino: int = 0
    n_componentes: int = 0
    variancia_explicada: float = 0.0
    treino: pd.DataFrame | None = None


def _ler_csv(caminho: Path) -> pd.DataFrame:
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    return pd.read_csv(caminho, low_memory=False)


def _avisar_nao_numericos(df: pd.DataFrame, features: list, rotulo: str) -> None:
    for coluna in features:
        valores = pd.to_numeric(df[coluna], errors="coerce")
        invalidos = df.loc[df[coluna].notna() & valores.isna(), coluna].unique()
        if len(invalidos) > 0:
            print(f"    [aviso] {rotulo}/{coluna}: valores não numéricos -> NaN: {invalidos[:10]}")


def preparar_cenario(nome: str, info: dict, cfg, manter_treino: bool = False) -> DadosCenario:
    treino = _ler_csv(Path(cfg.DIRETORIO_DADOS) / info["treino"])
    teste = _ler_csv(Path(cfg.DIRETORIO_DADOS) / info["teste"])

    faltantes = [c for c in cfg.FEATURES if c not in treino.columns or c not in teste.columns]
    if faltantes:
        raise ValueError(f"[{nome}] Colunas ausentes nas bases: {faltantes}")

    if cfg.COLUNA_ALVO not in teste.columns:
        raise ValueError(f"[{nome}] Coluna '{cfg.COLUNA_ALVO}' não encontrada no teste.")

    y = pd.to_numeric(teste[cfg.COLUNA_ALVO], errors="coerce")
    if y.isna().any() or not set(y.unique()) <= {0, 1}:
        raise ValueError(f"[{nome}] '{cfg.COLUNA_ALVO}' deve conter apenas 0 e 1, sem vazios.")
    y = y.astype(int).to_numpy()

    _avisar_nao_numericos(treino, cfg.FEATURES, f"{nome}/treino")
    _avisar_nao_numericos(teste, cfg.FEATURES, f"{nome}/teste")

    for coluna in cfg.FEATURES:
        treino[coluna] = pd.to_numeric(treino[coluna], errors="coerce")
        teste[coluna] = pd.to_numeric(teste[coluna], errors="coerce")

    x_tr = treino[cfg.FEATURES].replace([np.inf, -np.inf], np.nan)
    x_te = teste[cfg.FEATURES].replace([np.inf, -np.inf], np.nan)

    # 1) faltantes e constantes (decidido no treino)
    cols = x_tr.columns[x_tr.isna().mean() <= cfg.MISSING_MAX].tolist()
    cols = [c for c in cols if x_tr[c].nunique(dropna=True) > 1]

    # 2) redundância (Spearman)
    corr = x_tr[cols].corr(method="spearman").abs()
    triu = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    remover = [c for c in triu.columns if (triu[c] > cfg.CORR_MAX).any()]
    cols = [c for c in cols if c not in remover]

    # 3) imputação + Yeo-Johnson padronizado + clip
    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
    ])
    z_tr = np.clip(prep.fit_transform(x_tr[cols]), -cfg.CLIP_Z, cfg.CLIP_Z)
    z_te = np.clip(prep.transform(x_te[cols]), -cfg.CLIP_Z, cfg.CLIP_Z)

    # 4) PCA
    pca = PCA(n_components=cfg.VARIANCIA_PCA, random_state=cfg.SEED)
    p_tr = pca.fit_transform(z_tr)
    p_te = pca.transform(z_te)

    print(
        f"    features: {len(cfg.FEATURES)} -> {len(cols)} | PCA: {p_tr.shape[1]} comp. "
        f"({pca.explained_variance_ratio_.sum():.1%}) | treino: {len(p_tr)} | "
        f"teste: {len(p_te)} ({y.sum()} investigadas, {(y == 0).sum()} normais)"
    )

    return DadosCenario(
        nome=nome,
        rotulo=info.get("rotulo", nome),
        teste=teste,
        X_treino=p_tr,
        X_teste=p_te,
        y_teste=y,
        features_usadas=cols,
        n_treino=len(p_tr),
        n_componentes=p_tr.shape[1],
        variancia_explicada=float(pca.explained_variance_ratio_.sum()),
        treino=treino if manter_treino else None,
    )
