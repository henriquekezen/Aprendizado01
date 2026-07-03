# EEL891 — Classificador de Aprovação de Crédito

Projeto da disciplina EEL891 (Introdução ao Aprendizado de Máquina) — UFRJ — 2025-2

## Objetivo

Construir um classificador binário para prever se um solicitante de crédito será bom pagador ou ficará inadimplente, usando dados históricos de 20.000 solicitações.

## Competição Kaggle

[eel-891-2026-01-trabalho-1](https://www.kaggle.com/competitions/eel-891-2026-01-trabalho-1)

## Estrutura

```
data/          → Dados CSV e dicionário
src/           → Scripts Python por fase
docs/          → Documentação (PLANO_BASE.md + fases)
graficos/      → Visualizações geradas
submissions/   → Arquivos de submissão ao Kaggle
```

## Como executar

```bash
# Instalar dependências
pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm openpyxl

# Executar por fase
python src/fase1_exploracao.py
python src/fase2_preprocessamento.py
python src/fase3_selecao_atributos.py
python src/fase4_modelagem.py
python src/fase5_otimizacao.py
```

## Documentação

O plano completo do projeto está em [docs/PLANO_BASE.md](docs/PLANO_BASE.md).  
Cada fase possui sua documentação detalhada em `docs/`.

## Tecnologias

- Python 3.14
- Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- XGBoost / LightGBM
