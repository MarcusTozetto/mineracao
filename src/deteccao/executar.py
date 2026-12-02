"""
Pipeline completo de detecção de anomalias em partidas de futebol.

Executa, de uma vez:
  1. pré-processamento de cada cenário (treino_i -> teste_1_i);
  2. LOF, One-Class SVM e Isolation Forest com hiperparâmetros padrão;
  3. métricas (precision@k, recall@k, AUC-ROC, AP, tempo) -> metricas.csv;
  4. gráfico de scores para cada modelo x cenário (estilo grafico.py);
  5. Mann-Whitney por modelo x cenário -> mann_whitney.csv;
  6. Friedman + Wilcoxon entre modelos e bootstrap pareado por cenário;
  7. análise de sensibilidade dos hiperparâmetros (+ gráficos).

Uso (na raiz do repositório):
    python main.py deteccao                     # gera os cenários e roda tudo
    python -m src.deteccao.executar             # só os modelos (cenários já gerados)
    python -m src.deteccao.executar --sem-sensibilidade
    python -m src.deteccao.executar --modelos LOF IF --cenarios 1_1 1_2
"""

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

from src.deteccao import config_deteccao as cfg
from src.deteccao.dados import preparar_cenario
from src.deteccao.graficos import (grafico_auc_comparacao, grafico_curvas_roc, grafico_scores,
                      grafico_sensibilidade)
from src.deteccao.mann_whitney import executar_mann_whitney
from src.deteccao.metricas import calcular_metricas, metricas_limiar
from src.deteccao.modelos import criar_detector
from src.deteccao.sensibilidade import executar_sensibilidade, resumir_sensibilidade
from src.deteccao.wilcoxon_modelos import bootstrap_pareado, friedman_entre_modelos, wilcoxon_entre_modelos


def parse_args():
    p = argparse.ArgumentParser(description="Pipeline de detecção de anomalias no futebol")
    p.add_argument("--dados", type=str, help="pasta com treino1..4 e teste_1_1..1_4")
    p.add_argument("--saida", type=str, help="pasta de resultados")
    p.add_argument("--modelos", nargs="+", help="subconjunto de modelos (ex.: LOF IF)")
    p.add_argument("--cenarios", nargs="+", help="subconjunto de cenários (ex.: 1_1 1_2)")
    p.add_argument("--sem-sensibilidade", action="store_true", help="pula a análise de sensibilidade")
    # parse_known_args: quando roda pelo main.py da raiz, sys.argv ainda tem o nome da etapa
    return p.parse_known_args()[0]


def criar_pastas(base):
    pastas = {
        "base": base,
        "scores": base / "scores",
        "graf_scores": base / "graficos" / "scores",
        "graf_comp": base / "graficos" / "comparacao",
        "graf_sens": base / "graficos" / "sensibilidade",
    }
    for p in pastas.values():
        p.mkdir(parents=True, exist_ok=True)
    return pastas


def rodar_modelo(nome, dc, cfg):
    """Ajusta e pontua com N repetições (tempo = mediana). Retorna scores e tempos."""
    params = cfg.HIPERPARAMETROS[nome]
    t_ajuste, t_pont = [], []
    for _ in range(max(1, cfg.N_REPETICOES_TEMPO)):
        det = criar_detector(nome, params, cfg)
        t0 = time.perf_counter()
        det.ajustar(dc.X_treino)
        t1 = time.perf_counter()
        score_teste = det.pontuar(dc.X_teste)
        t2 = time.perf_counter()
        t_ajuste.append(t1 - t0)
        t_pont.append(t2 - t1)
    score_treino = det.pontuar_treino()
    tempos = {
        "tempo_ajuste_s": float(np.median(t_ajuste)),
        "tempo_pontuacao_s": float(np.median(t_pont)),
    }
    tempos["tempo_total_s"] = tempos["tempo_ajuste_s"] + tempos["tempo_pontuacao_s"]
    return det, score_treino, score_teste, tempos


def main():
    args = parse_args()
    if args.dados:
        cfg.DIRETORIO_DADOS = Path(args.dados)
    if args.saida:
        cfg.DIRETORIO_SAIDA = Path(args.saida)

    cenarios = {c: i for c, i in cfg.CENARIOS.items() if not args.cenarios or c in args.cenarios}
    modelos = [m for m in cfg.HIPERPARAMETROS if not args.modelos or m in args.modelos]
    rotulos = {c: i.get("rotulo", c) for c, i in cenarios.items()}
    pastas = criar_pastas(Path(cfg.DIRETORIO_SAIDA))
    inicio = time.perf_counter()

    # ---------------------------------------------------------- 1. dados
    print("\n[1/6] Pré-processamento")
    dados_cenarios = {}
    for nome, info in cenarios.items():
        print(f"  Cenário {info.get('rotulo', nome)} ({info['treino']} -> {info['teste']})")
        dados_cenarios[nome] = preparar_cenario(nome, info, cfg, manter_treino=cfg.SALVAR_SCORES_TREINO)

    # ---------------------------------------------------------- 2. modelos
    print("\n[2/6] Modelos")
    linhas, scores = [], {}
    for nome_c, dc in dados_cenarios.items():
        for m in modelos:
            det, s_tr, s_te, tempos = rodar_modelo(m, dc, cfg)
            scores[(m, nome_c)] = (dc.y_teste, s_te)

            limiar = float(np.quantile(s_tr, 1 - cfg.CONTAMINACAO))
            linha = {
                "modelo": m,
                "cenario": nome_c,
                "proporcao": rotulos[nome_c],
                "n_treino": dc.n_treino,
                "n_teste": len(dc.y_teste),
                "n_investigadas": int(dc.y_teste.sum()),
                "n_normais": int((dc.y_teste == 0).sum()),
                "taxa_base": float(dc.y_teste.mean()),
                "n_features": len(dc.features_usadas),
                "n_componentes_pca": dc.n_componentes,
            }
            linha.update(calcular_metricas(dc.y_teste, s_te, cfg.K_LISTA, cfg.SEED))
            linha.update(metricas_limiar(dc.y_teste, s_te, limiar))
            linha.update(tempos)
            linha.update({f"info_{k}": v for k, v in det.info().items()})
            linhas.append(linha)

            print(f"  {m:6s} | {rotulos[nome_c]} | AUC={linha['auc_roc']:.3f} "
                  f"AP={linha['average_precision']:.3f} | {tempos['tempo_total_s']:.2f}s")

            # scores por partida (como nos scripts originais)
            saida = dc.teste.copy()
            saida["anomalia_score"] = s_te
            saida["anomalia"] = np.where(s_te >= limiar, -1, 1)
            saida.sort_values("anomalia_score", ascending=False).to_csv(
                pastas["scores"] / f"teste_{m}_{nome_c}.csv", index=False)
            if cfg.SALVAR_SCORES_TREINO and dc.treino is not None:
                tr = dc.treino.copy()
                tr["anomalia_score"] = s_tr
                tr["anomalia"] = np.where(s_tr >= limiar, -1, 1)
                tr.sort_values("anomalia_score", ascending=False).to_csv(
                    pastas["scores"] / f"treino_{m}_{nome_c}.csv", index=False)

    df_metricas = pd.DataFrame(linhas)
    df_metricas.to_csv(pastas["base"] / "metricas.csv", index=False)

    colunas_metricas = (["auc_roc", "average_precision"]
                        + [f"precision_at_{k}" for k in cfg.K_LISTA]
                        + [f"recall_at_{k}" for k in cfg.K_LISTA]
                        + ["precision_limiar", "recall_limiar",
                           "tempo_ajuste_s", "tempo_pontuacao_s", "tempo_total_s"])
    df_metricas.melt(id_vars=["modelo", "cenario", "proporcao"], value_vars=colunas_metricas,
                     var_name="metrica", value_name="valor").to_csv(
        pastas["base"] / "metricas_formato_longo.csv", index=False)

    # Médias entre cenários (linha-resumo para a tabela do artigo)
    (df_metricas.groupby("modelo")[colunas_metricas].agg(["mean", "std"])
     .pipe(lambda t: t.set_axis([f"{a}_{b}" for a, b in t.columns], axis=1))
     .reset_index().to_csv(pastas["base"] / "metricas_media_cenarios.csv", index=False))

    # ---------------------------------------------------------- 3. gráficos de score
    print("\n[3/6] Gráficos de score")
    for (m, nome_c), (y, s) in scores.items():
        lim = df_metricas.query("modelo == @m and cenario == @nome_c")["limiar_score"].iloc[0]
        grafico_scores(
            s, y, f"{cfg.NOMES_MODELOS.get(m, m)} · Cenário {rotulos[nome_c]}",
            pastas["graf_scores"] / f"scores_{m}_{nome_c}.png", limiar=lim, dpi=cfg.DPI)
    grafico_curvas_roc(scores, modelos, rotulos, pastas["graf_comp"] / "curvas_roc.png", dpi=cfg.DPI)

    # ---------------------------------------------------------- 4. Mann-Whitney
    print("\n[4/6] Mann-Whitney")
    df_mw = executar_mann_whitney(scores, cfg)
    df_mw.insert(2, "proporcao", df_mw["cenario"].map(rotulos))
    df_mw.to_csv(pastas["base"] / "mann_whitney.csv", index=False)
    grafico_auc_comparacao(df_mw, rotulos, pastas["graf_comp"] / "auc_ic95.png", dpi=cfg.DPI)
    for _, r in df_mw.iterrows():
        print(f"  {r['modelo']:6s} | {r['proporcao']} | U={r['U']:.0f} p={r['p_unilateral']:.2e} "
              f"(Holm {r['p_unilateral_holm']:.2e}) | delta={r['cliff_delta']:.3f} ({r['magnitude_efeito']})")

    # ---------------------------------------------------------- 5. comparação entre modelos
    print("\n[5/6] Comparação entre modelos (Friedman, Wilcoxon, bootstrap pareado)")
    if len(modelos) >= 2:
        metricas_comp = [m for m in cfg.METRICAS_WILCOXON if m in df_metricas.columns]
        df_fr = friedman_entre_modelos(df_metricas, metricas_comp, cfg)
        if not df_fr.empty:
            df_fr.to_csv(pastas["base"] / "friedman.csv", index=False)
        df_wil = wilcoxon_entre_modelos(df_metricas, metricas_comp, cfg)
        df_wil.to_csv(pastas["base"] / "wilcoxon.csv", index=False)
        if len(cenarios) < 6:
            print(f"  [aviso] Wilcoxon com {len(cenarios)} cenários: menor p bilateral possível = "
                  f"{2 / 2 ** len(cenarios):.3f}. Veja bootstrap_pareado.csv para diferenças por cenário.")
        df_boot = bootstrap_pareado(scores, list(cenarios), modelos, cfg)
        df_boot.insert(1, "proporcao", df_boot["cenario"].map(rotulos))
        df_boot.to_csv(pastas["base"] / "bootstrap_pareado.csv", index=False)
    else:
        print("  só 1 modelo selecionado: comparação pulada.")

    # ---------------------------------------------------------- 6. sensibilidade
    if args.sem_sensibilidade:
        print("\n[6/6] Sensibilidade: pulada (--sem-sensibilidade)")
    else:
        print("\n[6/6] Análise de sensibilidade")
        cfg.SENSIBILIDADE = {m: g for m, g in cfg.SENSIBILIDADE.items() if m in modelos}
        df_sens = executar_sensibilidade(dados_cenarios, cfg)
        df_sens.insert(4, "proporcao", df_sens["cenario"].map(rotulos))
        df_sens.to_csv(pastas["base"] / "sensibilidade.csv", index=False)
        resumo, agregado = resumir_sensibilidade(df_sens, cfg)
        resumo.to_csv(pastas["base"] / "sensibilidade_resumo.csv", index=False)
        agregado.to_csv(pastas["base"] / "sensibilidade_importancia.csv", index=False)
        metricas_plot = [m for m in cfg.METRICAS_SENSIBILIDADE if m in df_sens.columns]
        for modelo, grade in cfg.SENSIBILIDADE.items():
            for parametro in grade:
                grafico_sensibilidade(
                    df_sens[df_sens["status"] == "ok"], modelo, parametro, metricas_plot, rotulos,
                    cfg.VALOR_PADRAO_SENSIBILIDADE.get((modelo, parametro)),
                    cfg.NOMES_MODELOS.get(modelo, modelo),
                    pastas["graf_sens"] / f"sens_{modelo}_{parametro}.png", dpi=cfg.DPI)
        falhas = df_sens[df_sens["status"] != "ok"]
        if len(falhas):
            print(f"  [aviso] {len(falhas)} combinações falharam (ver coluna 'status').")

    # ---------------------------------------------------------- registro da execução
    registro = {
        "data_execucao": datetime.now().isoformat(timespec="seconds"),
        "duracao_total_s": round(time.perf_counter() - inicio, 2),
        "versoes": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "maquina": platform.platform(),
        "cenarios": cenarios,
        "hiperparametros": {m: cfg.HIPERPARAMETROS[m] for m in modelos},
        "preprocessamento": {
            "missing_max": cfg.MISSING_MAX, "corr_max": cfg.CORR_MAX,
            "variancia_pca": cfg.VARIANCIA_PCA, "clip_z": cfg.CLIP_Z,
            "features_por_cenario": {c: d.features_usadas for c, d in dados_cenarios.items()},
            "componentes_pca": {c: d.n_componentes for c, d in dados_cenarios.items()},
        },
        "k_lista": cfg.K_LISTA, "contaminacao": cfg.CONTAMINACAO, "seed": cfg.SEED,
        "n_bootstrap": cfg.N_BOOTSTRAP, "n_permutacoes": cfg.N_PERMUTACOES,
        "n_bootstrap_pareado": cfg.N_BOOTSTRAP_PAREADO, "n_repeticoes_tempo": cfg.N_REPETICOES_TEMPO,
        "n_jobs": cfg.N_JOBS, "sensibilidade": None if args.sem_sensibilidade else cfg.SENSIBILIDADE,
    }
    with open(pastas["base"] / "config_execucao.json", "w", encoding="utf-8") as f:
        json.dump(registro, f, ensure_ascii=False, indent=2, default=str)

    print(f"\nConcluído em {registro['duracao_total_s']:.1f}s. Resultados em: {pastas['base'].resolve()}")


if __name__ == "__main__":
    main()
