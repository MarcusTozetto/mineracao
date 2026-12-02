"""Caminhos do projeto, centralizados.

Todos os scripts importam daqui, então funcionam independentemente da pasta
de onde são executados.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

DADOS_BRUTOS = RAIZ / "data" / "raw"
DADOS_PROCESSADOS = RAIZ / "data" / "processed"
DADOS_DETECCAO = RAIZ / "data" / "deteccao"   # bases de treino e teste da detecção
DADOS_TREINO = DADOS_DETECCAO / "treino"
DADOS_TESTE = DADOS_DETECCAO / "teste"

RESULTADOS = RAIZ / "results"
RESULTADOS_IMPUTACAO = RESULTADOS / "imputacao"
RESULTADOS_DETECCAO = RESULTADOS / "deteccao"
FIGURAS = RESULTADOS / "figures"

for _pasta in (DADOS_PROCESSADOS, DADOS_TREINO, DADOS_TESTE, RESULTADOS_IMPUTACAO, RESULTADOS_DETECCAO, FIGURAS):
    _pasta.mkdir(parents=True, exist_ok=True)
