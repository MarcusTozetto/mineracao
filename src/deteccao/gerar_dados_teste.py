"""
Gera bases SINTÉTICAS com o mesmo formato das reais, só para testar se o
pipeline roda do início ao fim. Os números não significam nada.

    python -m src.deteccao.gerar_dados_teste --saida dados_sinteticos
    python -m src.deteccao.executar --dados dados_sinteticos --saida resultados_teste
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.deteccao import config_deteccao as cfg


def gerar(n, deslocamento, rng):
    base = rng.normal(0, 1, size=(n, 8))
    mistura = rng.normal(0, 1, size=(8, len(cfg.FEATURES)))
    X = base @ mistura + rng.normal(0, 0.5, size=(n, len(cfg.FEATURES))) + deslocamento
    df = pd.DataFrame(X, columns=cfg.FEATURES)
    for c in ["FTHG", "FTAG", "HTHG", "HTAG", "HR", "AR", "virada"]:
        df[c] = np.clip(np.round(np.abs(df[c])), 0, 6).astype(int)
    df.loc[rng.random(n) < 0.02, "mov_casa"] = np.nan
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--saida", default="dados_sinteticos")
    p.add_argument("--n-treino", type=int, default=3000)
    args = p.parse_args()
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    for r in range(1, cfg.N_REPETICOES + 1):
        cenarios = cfg.cenarios_da_repeticao(r)
        primeiro = next(iter(cenarios.values()))
        (saida / primeiro["treino"]).parent.mkdir(parents=True, exist_ok=True)
        (saida / primeiro["teste"]).parent.mkdir(parents=True, exist_ok=True)
        gerar(args.n_treino, 0.0, rng).to_csv(saida / primeiro["treino"], index=False)
        for i, info in enumerate(cenarios.values(), start=1):
            inv = gerar(28, 0.0, rng) + rng.normal(0, 1.2, size=(28, len(cfg.FEATURES)))  # mais dispersas
            nor = gerar(28 * i, 0.0, rng)
            inv[cfg.COLUNA_ALVO] = 1
            nor[cfg.COLUNA_ALVO] = 0
            teste = pd.concat([inv, nor]).sample(frac=1, random_state=i).reset_index(drop=True)
            teste.to_csv(saida / info["teste"], index=False)
        print(f"repetição {r}: {primeiro['treino']} e {len(cenarios)} testes")


if __name__ == "__main__":
    main()
