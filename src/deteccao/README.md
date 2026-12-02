# src/deteccao — detecção de anomalias

Este pipeline compara **LOF**, **One-Class SVM** e **Isolation Forest** em 4 cenários (proporção de investigadas para normais no teste de 1:1, 1:2, 1:3 e 1:4). Todos os modelos usam os hiperparâmetros padrão e o mesmo pré-processamento.

## Como rodar (na raiz do repositório)

```bash
pip install -r requirements.txt

# 1) cenários + modelos, de uma vez (precisa da base completa: python main.py atributos)
python main.py deteccao

# 2) só os modelos, com os cenários já gerados
python -m src.deteccao.executar
python -m src.deteccao.executar --sem-sensibilidade            # mais rápido
python -m src.deteccao.executar --repeticoes 1                  # só uma repetição
python -m src.deteccao.executar --modelos LOF IF --cenarios 1_1 1_2

# testar o pipeline com dados sintéticos
python -m src.deteccao.gerar_dados_teste --saida dados_sinteticos
python -m src.deteccao.executar --dados dados_sinteticos --saida resultados_teste
```

Os cenários são gerados por `gerar_cenarios.py` a partir de
`data/raw/investigadas.csv` (28 partidas investigadas) e ficam em
`data/deteccao/`, separados em `treino/` (`treino_r1.csv … treino_r5.csv`) e
`teste/` (`teste_1_<i>_r<r>.csv`: proporção 1:i, repetição r).

**Repetições (média ± desvio padrão).** O experimento roda 5 vezes
(`N_REPETICOES` e `SEMENTES` em `config_deteccao.py`). Em cada repetição as
normais do teste são sorteadas de novo e o Isolation Forest usa outra semente.
O treino é o mesmo para os 4 cenários de uma repetição. Cada repetição grava
em `results/deteccao/repeticao_<r>/`, e o resumo vai para:
- `metricas_media_desvio.csv`: média e desvio de cada métrica por modelo e proporção
- `metricas_repeticoes.csv`: todas as linhas de todas as repetições
- `mann_whitney_resumo.csv`: AUC média, p de Holm mediano e em quantas repetições deu significativo

A sensibilidade roda só na primeira repetição (é cara e só descritiva).
`--repeticoes 1` roda uma só, para testes rápidos.
No teste, a coluna `investigada` vale 1 para as investigadas e 0 para as normais,
sorteadas da mesma liga e temporada. Os resultados vão para `results/deteccao/`.

## Estrutura

- `gerar_cenarios.py`: rótulo das investigadas e bases de treino/teste de cada cenário
- `config_deteccao.py`: caminhos, cenários, hiperparâmetros, valores de k e grades de sensibilidade
- `dados.py`: leitura, filtro de features, Yeo-Johnson e PCA, sempre ajustados só no treino
- `modelos.py`: LOF, OCSVM e IF com a mesma interface (score maior significa partida mais anômala)
- `metricas.py`: precision@k, recall@k, AUC-ROC, average precision e correção de Holm
- `mann_whitney.py`: Mann-Whitney, KS, IC da AUC, delta de Cliff e permutação, por modelo e cenário
- `wilcoxon_modelos.py`: Friedman, Wilcoxon par a par e bootstrap pareado entre modelos
- `sensibilidade.py`: análise one-at-a-time dos hiperparâmetros
- `graficos.py`: gráficos de score (estilo do grafico.py), curvas ROC, AUC com IC e sensibilidade
- `executar.py`: executa tudo
- `gerar_dados_teste.py`: bases sintéticas para testar o pipeline

## Saídas de cada repetição (`results/deteccao/repeticao_<r>/`)

**Métricas para o artigo**
- `metricas.csv`: uma linha por modelo e cenário, com AUC-ROC, AP, precision@k, recall@k, desempenho no limiar e tempos de ajuste, pontuação e total (mediana de N execuções)
- `metricas_formato_longo.csv`: as mesmas métricas no formato modelo, cenário, métrica, valor
- `metricas_media_cenarios.csv`: média e desvio de cada métrica entre os cenários

**Separação investigadas × normais**
- `mann_whitney.csv`: U, p unilateral e bilateral, p ajustado por Holm, KS, AUC com IC 95%, delta de Cliff e p de permutação

**Comparação entre modelos**
- `friedman.csv`: teste global por métrica, com o posto médio de cada modelo
- `wilcoxon.csv`: Wilcoxon pareado por cenário para cada métrica e par de modelos, com Holm
- `bootstrap_pareado.csv`: diferença entre modelos dentro de cada cenário, com IC 95% e p

**Sensibilidade**
- `sensibilidade.csv`: cada valor de hiperparâmetro em cada cenário, com todas as métricas
- `sensibilidade_resumo.csv`: mínimo, máximo, amplitude e valor no padrão
- `sensibilidade_importancia.csv`: amplitude média entre cenários, para ver qual hiperparâmetro mais influencia o resultado

**Outros**
- `scores/teste_<MODELO>_<CENARIO>.csv`: score de cada partida
- `graficos/scores/`: 12 gráficos, um por modelo e cenário
- `graficos/comparacao/`: `curvas_roc.png` e `auc_ic95.png`
- `graficos/sensibilidade/`: um gráfico por hiperparâmetro
- `config_execucao.json`: versões das bibliotecas, hiperparâmetros, features e PCA de cada cenário, para garantir a reprodutibilidade

## Hiperparâmetros padrão

O protocolo segue o ADBench (Han et al., 2022), que avalia os detectores com os padrões do PyOD e do scikit-learn.

- **LOF**: `n_neighbors = 20`, distância euclidiana. Breunig et al. (2000) recomendam MinPts ≥ 10.
- **OCSVM**: kernel RBF, `nu = 0.5`, `gamma = 'scale'` (Schölkopf et al., 2001).
- **IF**: `n_estimators = 100`, `max_samples = 256`, `max_features = 1.0`. Liu, Ting & Zhou (2008) mostram que t = 100 e ψ = 256 bastam.

## Observações metodológicas importantes

1. **O Wilcoxon com 4 cenários não chega a 5% de significância.** Com n = 4, o menor p bilateral exato possível é 2/2⁴ = 0,125, mesmo que um modelo vença em todos os cenários. A coluna `p_minimo_possivel` mostra isso. Por isso o pipeline também roda:
   - o **Friedman**, que com 3 modelos e 4 cenários consegue chegar a p ≈ 0,018;
   - o **bootstrap pareado dentro de cada cenário**, que reamostra as partidas do teste e compara os modelos na mesma reamostra. É ele que permite afirmar diferença em um cenário específico.
2. **A sensibilidade usa os rótulos do teste só para descrever o comportamento dos modelos.** Escolher o melhor valor da grade e reportá-lo como resultado seria tuning no teste.
3. **Precision@k depende da proporção de investigadas** (50%, 33%, 25% e 20%). Compare com a coluna `taxa_base` e use AUC-ROC ou AP para comparar cenários entre si.
4. **precision@28 é igual a recall@28**, porque k = 28 é o número de investigadas (é a R-precision).
5. **Tempo:** com `N_JOBS = 1` a comparação é justa, porque o OCSVM é single-thread. O tempo reportado é a mediana de `N_REPETICOES_TEMPO` execuções.

## Referências

- Breunig, M. M. et al. (2000). LOF: identifying density-based local outliers. *SIGMOD*.
- Schölkopf, B. et al. (2001). Estimating the support of a high-dimensional distribution. *Neural Computation*, 13(7).
- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation Forest. *ICDM*.
- Zhao, Y., Nasrullah, Z., Li, Z. (2019). PyOD: a Python toolbox for scalable outlier detection. *JMLR*, 20.
- Han, S. et al. (2022). ADBench: anomaly detection benchmark. *NeurIPS Datasets and Benchmarks*.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR*, 7.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6.
- Romano, J. et al. (2006). Appropriate statistics for ordinal level data (limiares do delta de Cliff). *Annual Meeting of the Florida Association of Institutional Research*.
