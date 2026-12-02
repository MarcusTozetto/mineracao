"""
Configuração central do pipeline de detecção de anomalias em partidas de futebol.

Tudo que você pode querer mudar (caminhos, cenários, hiperparâmetros, grades da
análise de sensibilidade, valores de k) está aqui. Os demais módulos só leem
este arquivo.
"""

from pathlib import Path

from src.config import DADOS_DETECCAO, RESULTADOS_DETECCAO

# ============================================================
# 1. CAMINHOS
# ============================================================

# Pasta onde estão os 4 treinos e os 4 testes (pode ser sobrescrita por --dados)
DIRETORIO_DADOS = DADOS_DETECCAO   # treino/ e teste/, gerados por src/deteccao/gerar_cenarios.py

# Pasta onde todos os resultados serão gravados (pode ser sobrescrita por --saida)
DIRETORIO_SAIDA = RESULTADOS_DETECCAO

# ============================================================
# 2. CENÁRIOS EXPERIMENTAIS
# ============================================================
# Cada cenário = 1 base de treino + 1 base de teste.
# No teste: 28 partidas investigadas e 28*i partidas normais (proporção 1:i).
#
# REPETIÇÕES: o experimento inteiro roda N_REPETICOES vezes. Em cada repetição
# as partidas normais do teste são sorteadas de novo (outra semente) e o
# Isolation Forest usa outra semente. Assim dá para reportar média e desvio
# padrão de cada métrica. (Rodar 5 vezes com a mesma semente daria desvio 0:
# LOF e OCSVM são determinísticos.)
# O treino é o mesmo para os 4 cenários de uma repetição: a base inteira sem
# as investigadas e sem as normais do maior teste (1:4), que contém os menores.

PROPORCOES = [1, 2, 3, 4]
N_REPETICOES = 5
SEMENTES = [42, 43, 44, 45, 46]          # uma por repetição


def cenarios_da_repeticao(r):
    """Arquivos de treino e teste da repetição r (1 a N_REPETICOES)."""
    return {
        f"1_{i}": {"treino": f"treino/treino_r{r}.csv",
                   "teste": f"teste/teste_1_{i}_r{r}.csv",
                   "rotulo": f"1:{i}"}
        for i in PROPORCOES
    }


CENARIOS = cenarios_da_repeticao(1)

# Coluna do teste com o rótulo (1 = investigada, 0 = normal)
COLUNA_ALVO = "investigada"

# ============================================================
# 3. FEATURES (mesmas dos scripts originais)
# ============================================================

FEATURES = [
    "FTHG", "FTAG", "HTHG", "HTAG",
    "HS", "AS", "HST", "AST",
    "HF", "AF", "HC", "AC", "HY", "AY",
    "HR", "AR",
    "odd_casa", "odd_empate", "odd_fora",
    "odd_max_casa", "odd_max_empate", "odd_max_fora",
    "odd_mais25", "odd_menos25",
    "prob_casa", "prob_empate", "prob_fora",
    "margem_1x2", "prob_mais25", "prob_menos25",
    "margem_gols",
    "prob_fech_casa", "prob_fech_empate", "prob_fech_fora",
    "margem_fech_1x2", "prob_fech_mais25",
    "prob_fech_menos25", "margem_fech_gols",
    "prob_resultado", "surpresa_resultado", "surpresa_gols",
    "forca_mercado", "gols_esperados", "desvio_gols",
    "dispersao_odds", "mov_casa", "mov_fora", "mov_mais25",
    "dif_finalizacoes", "dif_no_alvo", "dif_escanteios",
    "dominio_campo", "dominio_esperado", "desencontro_dominio",
    "vitoria_dominado", "conversao", "total_gols",
    "gols_2t", "prop_gols_2t", "vantagem_perdida",
    "virada", "perda_vantagem", "total_faltas",
    "total_cartoes", "total_vermelhos", "dif_cartoes",
    "indice_disciplina",
    "forma_casa", "ppj_casa", "saldo_casa",
    "forma_fora", "ppj_fora", "saldo_fora",
    "dif_forma", "posicao_casa", "posicao_rel_casa",
    "posicao_fora", "posicao_rel_fora", "dif_posicao",
    "progresso", "reta_final",
]

# ============================================================
# 4. PRÉ-PROCESSAMENTO (idêntico para todos os modelos;
#    ajustado SOMENTE no treino de cada cenário)
# ============================================================

MISSING_MAX = 0.50        # remove features com mais de 50% de faltantes no treino
CORR_MAX = 0.95           # remove uma de cada par com |Spearman| > 0.95
VARIANCIA_PCA = 0.95      # PCA retendo 95% da variância
CLIP_Z = 10               # recorte após Yeo-Johnson padronizado
CASAS_DECIMAIS_DEDUP = 6  # arredondamento para detectar pontos duplicados (LOF)

SEED = 42

# ============================================================
# 5. HIPERPARÂMETROS PADRÃO (sem tuning)
# ============================================================
# Protocolo: valores padrão das implementações de referência, como no
# benchmark ADBench (Han et al., 2022), que avalia os detectores com os
# hiperparâmetros padrão do PyOD (Zhao et al., 2019) / scikit-learn.
#
# LOF  : n_neighbors = 20 -> Breunig et al. (2000) recomendam MinPts >= 10 e
#        faixa típica 10-20; 20 é o padrão do scikit-learn e do PyOD.
#        Distância euclidiana (minkowski p=2), como no artigo original.
# OCSVM: kernel RBF, nu = 0.5, gamma = 'scale' -> Schölkopf et al. (2001);
#        nu = 0.5 é o padrão do scikit-learn/PyOD; 'scale' = 1/(d * Var(X)).
# IF   : n_estimators = 100, max_samples = 256, max_features = 1.0 ->
#        Liu, Ting & Zhou (2008) mostram que t = 100 árvores e subamostra
#        psi = 256 bastam; são os padrões do scikit-learn/PyOD
#        ('auto' = min(256, n)).
#
# Para mudar o protocolo (ex.: nu = 0.1), altere aqui; a análise de
# sensibilidade mostra o efeito de cada escolha.

HIPERPARAMETROS = {
    "LOF": {
        "n_neighbors": 20,
        "metric": "euclidean",
    },
    "OCSVM": {
        "kernel": "rbf",
        "nu": 0.5,
        "gamma": "scale",
    },
    "IF": {
        "n_estimators": 100,
        "max_samples": 256,
        "max_features": 1.0,
    },
}

NOMES_MODELOS = {
    "LOF": "Local Outlier Factor — LOF",
    "OCSVM": "One-Class SVM — OCSVM",
    "IF": "Isolation Forest — IF",
}

# Todos os modelos recebem o MESMO pré-processamento (Yeo-Johnson + PCA),
# para que a comparação isole o efeito do detector.

# n_jobs = 1 deixa a comparação de TEMPO justa (OCSVM do scikit-learn é
# single-thread; LOF e IF aceitam paralelismo). Use -1 se só quiser velocidade.
N_JOBS = 1

# Se o treino for muito grande, o OCSVM (O(n^2)~O(n^3)) pode ficar lento.
# None = usa o treino inteiro. Ex.: 20000 = subamostra aleatória para o ajuste.
MAX_AMOSTRAS_OCSVM = None

# ============================================================
# 6. MÉTRICAS
# ============================================================

K_LISTA = [5, 10, 20, 28]     # precision@k e recall@k (28 = nº de investigadas)
CONTAMINACAO = 0.03           # limiar binário = percentil 97% do score no treino
N_REPETICOES_TEMPO = 3        # tempo reportado = mediana de N execuções

# ============================================================
# 7. TESTES ESTATÍSTICOS
# ============================================================

ALFA = 0.05
N_BOOTSTRAP = 10000           # IC da AUC (Mann-Whitney)
N_PERMUTACOES = 10000         # teste de permutação da AUC
N_BOOTSTRAP_PAREADO = 2000    # bootstrap pareado entre modelos (por cenário)

# Métricas comparadas pelo Wilcoxon entre modelos
# (para tempo, menor é melhor; para as demais, maior é melhor)
METRICAS_WILCOXON = (
    ["auc_roc", "average_precision"]
    + [f"precision_at_{k}" for k in K_LISTA]
    + [f"recall_at_{k}" for k in K_LISTA]
    + ["tempo_ajuste_s", "tempo_pontuacao_s", "tempo_total_s"]
)

# ============================================================
# 8. ANÁLISE DE SENSIBILIDADE (one-at-a-time em torno do padrão)
# ============================================================
# gamma_fator multiplica o gamma 'scale': gamma = fator / (d * Var(X)).
# Assim a grade é comparável entre cenários com nº de componentes diferente.

SENSIBILIDADE = {
    "LOF": {
        "n_neighbors": [5, 10, 15, 20, 30, 50, 75, 100, 150],
    },
    "OCSVM": {
        "nu": [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
        "gamma_fator": [0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0],
    },
    "IF": {
        "n_estimators": [10, 25, 50, 100, 200, 500],
        "max_samples": [32, 64, 128, 256, 512, 1024, 2048],
        "max_features": [0.25, 0.5, 0.75, 1.0],
    },
}

# Valor da grade que corresponde ao padrão (para marcar nos gráficos)
VALOR_PADRAO_SENSIBILIDADE = {
    ("LOF", "n_neighbors"): 20,
    ("OCSVM", "nu"): 0.5,
    ("OCSVM", "gamma_fator"): 1.0,
    ("IF", "n_estimators"): 100,
    ("IF", "max_samples"): 256,
    ("IF", "max_features"): 1.0,
}

METRICAS_SENSIBILIDADE = ["auc_roc", "average_precision", "precision_at_10", "recall_at_28"]

# ============================================================
# 9. SAÍDAS
# ============================================================

SALVAR_SCORES_TREINO = False  # True grava o score de cada partida do treino (8 arquivos grandes)
DPI = 300
