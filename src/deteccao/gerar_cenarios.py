"""Rótulo das partidas investigadas e bases de treino/teste da detecção.

Entrada
    data/processed/futebol_base_completa.csv   base com todos os atributos
    data/raw/investigadas.csv                  partidas investigadas
        colunas obrigatórias: Date (AAAA-MM-DD ou DD/MM/AAAA), HomeTeam, AwayTeam
        (nomes dos times como no Football-Data; Div é opcional)

Saídas
    data/processed/futebol_base_rotulada.csv   base completa + coluna investigada (1/0)
    data/deteccao/teste/teste_1_<i>_r<r>.csv   28 investigadas + 28·i normais (repetição r)
    data/deteccao/treino/treino_r<r>.csv       resto da base, sem nenhuma partida dos testes de r
    results/deteccao/cenarios_resumo.csv       tamanho de cada cenário
    results/deteccao/investigadas_nao_encontradas.csv (se houver)

Amostragem das normais (i = 1 a 4)
    Para cada investigada, sorteia i partidas normais da MESMA liga e temporada,
    para que o teste não seja fácil por causa da liga ou da época. Os sorteios
    são aninhados: as normais do 1:1 estão no 1:2, que estão no 1:3, e assim
    por diante, então a diferença entre cenários vem só da proporção.
    Se a liga/temporada não tiver normais suficientes, completa com a mesma liga.

Repetições: tudo isso é feito N_REPETICOES vezes (config_deteccao.py), cada
uma com outra semente, para dar média e desvio padrão das métricas.

O treino não tem rótulo (a detecção é não supervisionada). Ele exclui todas as
investigadas e todas as normais dos testes daquela repetição.
"""
import numpy as np
import pandas as pd

from src.config import DADOS_BRUTOS, DADOS_PROCESSADOS, DADOS_TESTE, DADOS_TREINO, RESULTADOS_DETECCAO

from src.deteccao.config_deteccao import N_REPETICOES, PROPORCOES, SEMENTES
CHAVE = ["Date", "HomeTeam", "AwayTeam"]


def normalizar_nome(serie):
    return serie.astype(str).str.strip().str.casefold()


def ler_investigadas():
    arquivo = DADOS_BRUTOS / "investigadas.csv"
    inv = pd.read_csv(arquivo)
    faltando = [c for c in CHAVE if c not in inv.columns]
    if faltando:
        raise ValueError(f"{arquivo} precisa das colunas {CHAVE}; faltam {faltando}")
    inv["Date"] = pd.to_datetime(inv["Date"], dayfirst="/" in str(inv["Date"].iloc[0])).dt.strftime("%Y-%m-%d")
    inv["_casa"] = normalizar_nome(inv["HomeTeam"])
    inv["_fora"] = normalizar_nome(inv["AwayTeam"])
    return inv.drop_duplicates(["Date", "_casa", "_fora"])


def rotular(base, inv):
    base = base.copy()
    base["_casa"] = normalizar_nome(base["HomeTeam"])
    base["_fora"] = normalizar_nome(base["AwayTeam"])

    juncao = inv[["Date", "_casa", "_fora"]].merge(
        base[["Date", "_casa", "_fora"]].reset_index(), on=["Date", "_casa", "_fora"], how="left")
    nao_encontradas = inv.loc[juncao["index"].isna().to_numpy(), ["Date", "HomeTeam", "AwayTeam"]]

    base["investigada"] = 0
    base.loc[juncao["index"].dropna().astype(int), "investigada"] = 1
    return base.drop(columns=["_casa", "_fora"]), nao_encontradas


def sortear_normais(base, max_i, rng):
    """Para cada investigada, uma fila embaralhada de normais da mesma liga e temporada."""
    normais = base[base["investigada"] == 0]
    usadas = set()
    filas = []
    for _, partida in base[base["investigada"] == 1].iterrows():
        mesma = normais[(normais["Div"] == partida["Div"]) & (normais["Season"] == partida["Season"])]
        candidatas = [i for i in rng.permutation(mesma.index) if i not in usadas]
        if len(candidatas) < max_i:   # completa com a mesma liga, outras temporadas
            liga = normais[normais["Div"] == partida["Div"]]
            candidatas += [i for i in rng.permutation(liga.index) if i not in usadas and i not in candidatas]
        escolhidas = candidatas[:max_i]
        usadas.update(escolhidas)
        filas.append(escolhidas)
    return filas


def main():
    base = pd.read_csv(DADOS_PROCESSADOS / "futebol_base_completa.csv", low_memory=False)
    inv = ler_investigadas()
    base, nao_encontradas = rotular(base, inv)

    n_inv = int(base["investigada"].sum())
    print(f"Investigadas na lista: {len(inv)} | encontradas na base: {n_inv}")
    if len(nao_encontradas):
        print("Não encontradas (confira data e nome dos times como no Football-Data):")
        print(nao_encontradas.to_string(index=False))
        nao_encontradas.to_csv(RESULTADOS_DETECCAO / "investigadas_nao_encontradas.csv", index=False)

    base.to_csv(DADOS_PROCESSADOS / "futebol_base_rotulada.csv", index=False)
    idx_inv = base.index[base["investigada"] == 1].tolist()

    for antigo in list(DADOS_TREINO.glob("*.csv")) + list(DADOS_TESTE.glob("*.csv")):
        antigo.unlink()   # evita misturar com arquivos de uma execução anterior

    resumo = []
    for r, semente in enumerate(SEMENTES[:N_REPETICOES], start=1):
        rng = np.random.default_rng(semente)
        filas = sortear_normais(base, max(PROPORCOES), rng)

        # treino único da repetição: sem investigadas e sem as normais do maior teste
        todas_normais = [idx for fila in filas for idx in fila]
        treino = base.drop(index=idx_inv + todas_normais).drop(columns="investigada")
        treino.to_csv(DADOS_TREINO / f"treino_r{r}.csv", index=False)

        for i in PROPORCOES:
            idx_normais = [idx for fila in filas for idx in fila[:i]]
            teste = base.loc[idx_inv + idx_normais].sample(frac=1, random_state=semente + i)
            teste.to_csv(DADOS_TESTE / f"teste_1_{i}_r{r}.csv", index=False)
            resumo.append({"repeticao": r, "semente": semente, "cenario": f"1:{i}",
                           "teste": len(teste), "investigadas": len(idx_inv),
                           "normais": len(idx_normais), "treino": len(treino)})
        print(f"repetição {r} (semente {semente}) | treino {len(treino)} | "
              + " | ".join(f"1:{i} {len(idx_inv) * (i + 1)}" for i in PROPORCOES))

    pd.DataFrame(resumo).to_csv(RESULTADOS_DETECCAO / "cenarios_resumo.csv", index=False)
    print(f"\nTreinos em {DADOS_TREINO}\nTestes em {DADOS_TESTE}")


if __name__ == "__main__":
    main()
