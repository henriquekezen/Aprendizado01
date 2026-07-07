"""
Fase 3 — Analise e Selecao de Atributos

Objetivo: analisar quais atributos contribuem para prever `inadimplente`,
identificar redundancias e riscos de overfitting, e preparar conjuntos
candidatos de features para a Fase 4.

Entradas (da Fase 2 revisada):
  - artifacts/fase2_revisao/X_treino_balanceado.npz
  - artifacts/fase2_revisao/y_treino.csv
  - artifacts/fase2_revisao/features_balanceadas.csv
  - artifacts/fase2_revisao/feature_metadata.csv
  - artifacts/fase2_revisao/variaveis_auditoria.csv
  - artifacts/fase2_revisao/metadata.json

Saidas:
  - artifacts/fase3/ranking_features.csv
  - artifacts/fase3/ranking_variaveis_originais.csv
  - artifacts/fase3/importancia_por_grupo_etico.csv
  - artifacts/fase3/features_sem_sensiveis.csv          (= balanceado, pois sensiveis ja foram removidas)
  - artifacts/fase3/features_sem_sensiveis_sem_geografia.csv
  - artifacts/fase3/features_balanceadas.csv
  - artifacts/fase3/variaveis_auditoria_referencia.csv
  - artifacts/fase3/metadata.json
  - graficos/fase3/*.png
  - docs/FASE3_SELECAO_ATRIBUTOS.md
"""

from __future__ import annotations

import json
import textwrap
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
ARTIFACTS_F2 = ROOT / "artifacts" / "fase2_revisao"
ARTIFACTS_F3 = ROOT / "artifacts" / "fase3"
GRAFICOS_DIR = ROOT / "graficos" / "fase3"

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def load_inputs() -> tuple:
    """Load all phase 2 revised artifacts."""
    X = sparse.load_npz(ARTIFACTS_F2 / "X_treino_balanceado.npz")
    y = pd.read_csv(ARTIFACTS_F2 / "y_treino.csv").squeeze()
    features = pd.read_csv(ARTIFACTS_F2 / "features_balanceadas.csv")["feature"].tolist()
    metadata_f2 = json.loads((ARTIFACTS_F2 / "metadata.json").read_text(encoding="utf-8"))
    feature_meta = pd.read_csv(ARTIFACTS_F2 / "feature_metadata.csv")
    audit = pd.read_csv(ARTIFACTS_F2 / "variaveis_auditoria.csv")
    return X, y, features, metadata_f2, feature_meta, audit


# ---------------------------------------------------------------------------
# 1. Frequency and variance analysis
# ---------------------------------------------------------------------------

def frequency_variance_analysis(
    X: sparse.spmatrix, features: list[str]
) -> pd.DataFrame:
    """Detect constant, near-constant, and rare features."""
    X_dense_cols: list[dict] = []
    n = X.shape[0]

    for i, fname in enumerate(features):
        col = X[:, i]
        if sparse.issparse(col):
            col = col.toarray().ravel()
        else:
            col = np.asarray(col).ravel()

        nonzero_count = int(np.count_nonzero(col))
        zero_count = n - nonzero_count
        variance = float(np.var(col))
        unique_vals = int(len(np.unique(col)))
        max_freq = max(nonzero_count, zero_count) / n

        X_dense_cols.append({
            "feature": fname,
            "nonzero_count": nonzero_count,
            "zero_count": zero_count,
            "nonzero_pct": round(nonzero_count / n * 100, 2),
            "variance": round(variance, 8),
            "unique_values": unique_vals,
            "max_category_freq_pct": round(max_freq * 100, 2),
            "is_near_constant": variance < 1e-6,
            "is_very_rare": (nonzero_count / n) < 0.01,
        })

    return pd.DataFrame(X_dense_cols)


# ---------------------------------------------------------------------------
# 2. Statistical ranking (mutual_info + chi2 for non-negative)
# ---------------------------------------------------------------------------

def statistical_ranking(
    X: sparse.spmatrix,
    y: pd.Series,
    features: list[str],
) -> pd.DataFrame:
    """Compute mutual_info_classif and chi2 (on non-negative features)."""
    # Mutual information (works on any feature)
    mi_scores = mutual_info_classif(
        X, y, discrete_features="auto", random_state=RANDOM_STATE, n_neighbors=5,
    )

    # chi2 needs non-negative inputs. One-hot / flag features are already
    # non-negative. Scaled numeric features can be negative (RobustScaler).
    # We scale to [0, 1] using MinMaxScaler for chi2 only.
    if sparse.issparse(X):
        X_dense = X.toarray()
    else:
        X_dense = np.asarray(X)

    X_nonneg = MinMaxScaler().fit_transform(X_dense)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi2_scores, chi2_pvalues = chi2(X_nonneg, y)

    df = pd.DataFrame({
        "feature": features,
        "mutual_info": np.round(mi_scores, 6),
        "chi2_score": np.round(chi2_scores, 4),
        "chi2_pvalue": np.round(chi2_pvalues, 6),
    })

    df["mi_rank"] = df["mutual_info"].rank(ascending=False, method="min").astype(int)
    df["chi2_rank"] = df["chi2_score"].rank(ascending=False, method="min").astype(int)

    return df


# ---------------------------------------------------------------------------
# 3. Tree-based importance (ExtraTreesClassifier)
# ---------------------------------------------------------------------------

def tree_importance(
    X: sparse.spmatrix,
    y: pd.Series,
    features: list[str],
) -> pd.DataFrame:
    """Train a preliminary ExtraTreesClassifier and extract importances."""
    clf = ExtraTreesClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X, y)

    importances = clf.feature_importances_
    df = pd.DataFrame({
        "feature": features,
        "tree_importance": np.round(importances, 8),
    })
    df["tree_rank"] = df["tree_importance"].rank(ascending=False, method="min").astype(int)
    return df


# ---------------------------------------------------------------------------
# 4. Aggregate by original variable
# ---------------------------------------------------------------------------

def aggregate_by_variable(
    ranking: pd.DataFrame,
    feature_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Sum importances per original variable."""
    merged = ranking.merge(
        feature_meta[["feature_processada", "variavel_original", "grupo_etico",
                       "uso_recomendado", "asterisco_performance"]],
        left_on="feature",
        right_on="feature_processada",
        how="left",
    )

    agg = merged.groupby("variavel_original").agg(
        mutual_info_total=("mutual_info", "sum"),
        chi2_total=("chi2_score", "sum"),
        tree_importance_total=("tree_importance", "sum"),
        n_features=("feature", "count"),
        grupo_etico=("grupo_etico", "first"),
        uso_recomendado=("uso_recomendado", "first"),
        asterisco=("asterisco_performance", "first"),
    ).reset_index()

    # Combined rank: average of individual ranks
    for col in ["mutual_info_total", "chi2_total", "tree_importance_total"]:
        agg[f"{col}_rank"] = agg[col].rank(ascending=False, method="min").astype(int)

    agg["rank_medio"] = (
        (agg["mutual_info_total_rank"] +
         agg["chi2_total_rank"] +
         agg["tree_importance_total_rank"]) / 3
    ).round(2)

    agg = agg.sort_values("rank_medio")
    return agg


# ---------------------------------------------------------------------------
# 5. Ethical group analysis
# ---------------------------------------------------------------------------

def ethical_group_importance(
    ranking: pd.DataFrame,
    feature_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate importance by ethical group."""
    merged = ranking.merge(
        feature_meta[["feature_processada", "grupo_etico", "asterisco_performance"]],
        left_on="feature",
        right_on="feature_processada",
        how="left",
    )

    agg = merged.groupby("grupo_etico").agg(
        mutual_info_total=("mutual_info", "sum"),
        chi2_total=("chi2_score", "sum"),
        tree_importance_total=("tree_importance", "sum"),
        n_features=("feature", "count"),
        pct_com_asterisco=("asterisco_performance", "mean"),
    ).reset_index()

    # Percentage of total importance
    total_tree = agg["tree_importance_total"].sum()
    agg["tree_importance_pct"] = (agg["tree_importance_total"] / total_tree * 100).round(2)

    total_mi = agg["mutual_info_total"].sum()
    agg["mutual_info_pct"] = (agg["mutual_info_total"] / total_mi * 100).round(2)

    agg = agg.sort_values("tree_importance_pct", ascending=False)
    return agg


# ---------------------------------------------------------------------------
# 6. Generate candidate feature sets
# ---------------------------------------------------------------------------

def generate_candidate_sets(
    features: list[str],
    feature_meta: pd.DataFrame,
    audit: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Generate the 4 candidate feature sets described in the plan."""
    candidates = {}

    # 1. variaveis_auditoria_referencia — just the audit table
    candidates["variaveis_auditoria_referencia"] = audit.copy()

    # 2. features_sem_sensiveis — the balanced set already excludes sensitives
    # So this is the full balanced feature set.
    candidates["features_sem_sensiveis"] = pd.DataFrame({"feature": features})

    # 3. features_sem_sensiveis_sem_geografia — remove geography-related features
    geography_groups = {"geografia_agregada", "estabilidade_mobilidade"}
    geo_features = set(
        feature_meta.loc[
            feature_meta["grupo_etico"].isin(geography_groups), "feature_processada"
        ].tolist()
    )
    no_geo_features = [f for f in features if f not in geo_features]
    candidates["features_sem_sensiveis_sem_geografia"] = pd.DataFrame(
        {"feature": no_geo_features}
    )

    # 4. features_balanceadas — recommended candidate
    # Include: socioeconomica, operacional, perfil_residencial_familiar
    # + faixa_etaria, regiao_reside (if they pass tests — include for now)
    # + estabilidade_mobilidade (if not a strong proxy — include for now)
    # All features already in the balanced set qualify.
    candidates["features_balanceadas"] = pd.DataFrame({"feature": features})

    return candidates


# ---------------------------------------------------------------------------
# 7. Alerts for asterisk variables
# ---------------------------------------------------------------------------

def generate_alerts(
    var_ranking: pd.DataFrame,
    group_importance: pd.DataFrame,
) -> list[str]:
    """Generate textual alerts for asterisk / high-importance issues."""
    alerts: list[str] = []
    n_vars = len(var_ranking)

    # Threshold: top 25% by rank_medio
    top_threshold = n_vars * 0.25

    asterisk_vars = var_ranking[var_ranking["asterisco"] == True]
    for _, row in asterisk_vars.iterrows():
        name = row["variavel_original"]
        rank = row["rank_medio"]
        if rank <= top_threshold:
            alerts.append(
                f"ALERTA: variavel com asterisco `{name}` aparece no top 25% "
                f"(rank medio = {rank:.1f}). Requer teste de ablacao na Fase 4."
            )

    # Check ethical groups with asterisks
    for _, row in group_importance.iterrows():
        if row["pct_com_asterisco"] > 0 and row["tree_importance_pct"] > 15:
            alerts.append(
                f"ALERTA: grupo etico `{row['grupo_etico']}` responde por "
                f"{row['tree_importance_pct']:.1f}% da importancia de arvores "
                f"e contem features com asterisco."
            )

    if not alerts:
        alerts.append("Nenhum alerta critico gerado. Asteriscos dentro de faixas esperadas.")

    return alerts


# ---------------------------------------------------------------------------
# 8. Plots
# ---------------------------------------------------------------------------

def plot_top_features(ranking: pd.DataFrame, n: int = 30) -> Path:
    """Bar chart of top N features by tree importance."""
    top = ranking.nlargest(n, "tree_importance").sort_values("tree_importance")

    fig, ax = plt.subplots(figsize=(10, max(8, n * 0.3)))
    colors = ["#2196F3" if not name.startswith("categorical__faixa_etaria")
              and not name.startswith("categorical__regiao_reside")
              and not name.startswith("categorical__mora_onde_nasceu")
              and not name.startswith("categorical__trabalha_onde_reside")
              else "#FF9800"
              for name in top["feature"]]

    ax.barh(range(len(top)), top["tree_importance"], color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=7)
    ax.set_xlabel("Importancia (ExtraTrees)")
    ax.set_title(f"Top {n} Features — Importancia por ExtraTreesClassifier")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#2196F3", label="Sem asterisco"),
            plt.Rectangle((0, 0), 1, 1, color="#FF9800", label="Com asterisco"),
        ],
        loc="lower right",
    )
    fig.tight_layout()
    path = GRAFICOS_DIR / "top_features_importancia.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_top_variables(var_ranking: pd.DataFrame, n: int = 20) -> Path:
    """Bar chart of top N original variables by tree importance."""
    top = var_ranking.nlargest(n, "tree_importance_total").sort_values("tree_importance_total")

    fig, ax = plt.subplots(figsize=(10, max(6, n * 0.35)))
    colors = ["#FF9800" if row["asterisco"] else "#2196F3" for _, row in top.iterrows()]
    ax.barh(range(len(top)), top["tree_importance_total"], color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["variavel_original"], fontsize=9)
    ax.set_xlabel("Importancia Agregada (ExtraTrees)")
    ax.set_title(f"Top {n} Variaveis Originais — Importancia Agregada")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#2196F3", label="Sem asterisco"),
            plt.Rectangle((0, 0), 1, 1, color="#FF9800", label="Com asterisco"),
        ],
        loc="lower right",
    )
    fig.tight_layout()
    path = GRAFICOS_DIR / "top_variaveis_originais.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_ethical_groups(group_imp: pd.DataFrame) -> Path:
    """Stacked bar chart of importance by ethical group."""
    df = group_imp.sort_values("tree_importance_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    colors_map = {
        "socioeconomica": "#4CAF50",
        "operacional": "#2196F3",
        "perfil_residencial_familiar": "#9C27B0",
        "idade_controlada": "#FF9800",
        "geografia_agregada": "#F44336",
        "estabilidade_mobilidade": "#FF5722",
    }
    colors = [colors_map.get(g, "#999999") for g in df["grupo_etico"]]

    bars = ax.barh(df["grupo_etico"], df["tree_importance_pct"], color=colors)
    ax.set_xlabel("% da Importancia Total (ExtraTrees)")
    ax.set_title("Importancia por Grupo Etico")

    # Add percentage labels
    for bar, pct in zip(bars, df["tree_importance_pct"]):
        ax.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%", va="center", fontsize=9,
        )

    fig.tight_layout()
    path = GRAFICOS_DIR / "importancia_por_grupo_etico.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cardinality_vs_importance(var_ranking: pd.DataFrame) -> Path:
    """Scatter plot: number of features (cardinality proxy) vs tree importance."""
    fig, ax = plt.subplots(figsize=(9, 6))

    colors = ["#FF9800" if row["asterisco"] else "#2196F3" for _, row in var_ranking.iterrows()]
    ax.scatter(
        var_ranking["n_features"],
        var_ranking["tree_importance_total"],
        c=colors, s=60, alpha=0.7, edgecolors="white", linewidth=0.5,
    )

    # Label top variables
    top5 = var_ranking.nlargest(5, "tree_importance_total")
    for _, row in top5.iterrows():
        ax.annotate(
            row["variavel_original"],
            (row["n_features"], row["tree_importance_total"]),
            fontsize=7, alpha=0.8,
            xytext=(5, 5), textcoords="offset points",
        )

    ax.set_xlabel("Numero de Features Processadas")
    ax.set_ylabel("Importancia Agregada (ExtraTrees)")
    ax.set_title("Cardinalidade vs Importancia — Variaveis Originais")
    ax.legend(
        handles=[
            plt.scatter([], [], color="#2196F3", label="Sem asterisco"),
            plt.scatter([], [], color="#FF9800", label="Com asterisco"),
        ],
        loc="upper right",
    )
    fig.tight_layout()
    path = GRAFICOS_DIR / "cardinalidade_vs_importancia.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_candidate_comparison(
    candidates: dict[str, pd.DataFrame],
) -> Path:
    """Bar chart comparing the number of features in each candidate set."""
    names = list(candidates.keys())
    sizes = [len(df) for df in candidates.values()]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names, sizes, color=["#4CAF50", "#2196F3", "#FF9800", "#9C27B0"])
    for bar, s in zip(bars, sizes):
        ax.text(
            bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            str(s), va="center", fontsize=10,
        )
    ax.set_xlabel("Numero de Features / Linhas")
    ax.set_title("Conjuntos Candidatos para a Fase 4")
    fig.tight_layout()
    path = GRAFICOS_DIR / "comparacao_conjuntos_candidatos.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 9. Report generation
# ---------------------------------------------------------------------------

def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Nenhum registro._"
    string_df = df.astype("object").where(pd.notna(df), "")
    headers = [str(c) for c in string_df.columns]
    rows = [[str(v) for v in row] for row in string_df.to_numpy()]
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
    ])


def write_report(
    freq_analysis: pd.DataFrame,
    feature_ranking: pd.DataFrame,
    var_ranking: pd.DataFrame,
    group_importance: pd.DataFrame,
    candidates: dict[str, pd.DataFrame],
    alerts: list[str],
) -> None:
    """Write docs/FASE3_SELECAO_ATRIBUTOS.md"""

    # Summaries for the report
    near_constant = freq_analysis[freq_analysis["is_near_constant"]]
    very_rare = freq_analysis[freq_analysis["is_very_rare"]]

    top20_features = feature_ranking.nlargest(20, "tree_importance")[[
        "feature", "tree_importance", "mutual_info", "chi2_score",
        "tree_rank", "mi_rank", "chi2_rank",
    ]]

    top15_vars = var_ranking.head(15)[[
        "variavel_original", "tree_importance_total", "mutual_info_total",
        "chi2_total", "n_features", "grupo_etico", "asterisco", "rank_medio",
    ]]

    group_summary = group_importance[[
        "grupo_etico", "tree_importance_pct", "mutual_info_pct",
        "n_features", "pct_com_asterisco",
    ]].copy()
    group_summary["pct_com_asterisco"] = (group_summary["pct_com_asterisco"] * 100).round(1)

    alerts_text = "\n".join(f"- {a}" for a in alerts)

    candidate_sizes = "\n".join([
        f"| `{name}` | {len(df)} |"
        for name, df in candidates.items()
    ])

    content = f"""\
# Fase 3 — Analise e Selecao de Atributos

## Objetivo

Analisar quais atributos contribuem para prever `inadimplente`, identificar redundancias e riscos de overfitting, e preparar conjuntos candidatos de features para a Fase 4.

A Fase 3 nao escolhe o modelo final. Ela produz evidencia tecnica e etica para que a modelagem compare alternativas com validacao cruzada.

## Entradas Utilizadas

- `artifacts/fase2_revisao/X_treino_balanceado.npz` (20.000 x 134)
- `artifacts/fase2_revisao/y_treino.csv`
- `artifacts/fase2_revisao/features_balanceadas.csv` (134 features)
- `artifacts/fase2_revisao/feature_metadata.csv`
- `artifacts/fase2_revisao/variaveis_auditoria.csv`

## 1. Analise de Frequencia e Variancia

{len(near_constant)} features quase constantes detectadas (variancia < 1e-6).
{len(very_rare)} features muito raras detectadas (presenca < 1% das amostras).

### Features quase constantes

{markdown_table(near_constant[["feature", "variance", "nonzero_pct", "unique_values"]].head(20)) if len(near_constant) > 0 else "_Nenhuma feature quase constante._"}

### Features muito raras

{markdown_table(very_rare[["feature", "nonzero_pct", "nonzero_count", "max_category_freq_pct"]].head(20)) if len(very_rare) > 0 else "_Nenhuma feature muito rara._"}

## 2. Ranking Estatistico

### Top 20 Features por Importancia (ExtraTrees)

{markdown_table(top20_features)}

## 3. Ranking de Variaveis Originais (Agregado)

{markdown_table(top15_vars)}

## 4. Importancia por Grupo Etico

{markdown_table(group_summary)}

## 5. Alertas de Performance e Etica

{alerts_text}

## 6. Conjuntos Candidatos para a Fase 4

| Conjunto | Features/Registros |
| --- | --- |
{candidate_sizes}

### Descricao dos conjuntos

- **variaveis_auditoria_referencia**: tabela separada com variaveis sensiveis e proxies, alinhada por `id_solicitante`, apenas para auditoria de vies.
- **features_sem_sensiveis**: conjunto balanceado completo (sensiveis ja foram removidas na Fase 2 revisada).
- **features_sem_sensiveis_sem_geografia**: remove todas as features de geografia agregada e estabilidade/mobilidade.
- **features_balanceadas**: conjunto recomendado como candidato principal, incluindo todas as features aprovadas.

## 7. Graficos Gerados

- `graficos/fase3/top_features_importancia.png`
- `graficos/fase3/top_variaveis_originais.png`
- `graficos/fase3/importancia_por_grupo_etico.png`
- `graficos/fase3/cardinalidade_vs_importancia.png`
- `graficos/fase3/comparacao_conjuntos_candidatos.png`

## 8. Riscos e Cuidados Identificados

| Risco | Mitigacao |
| --- | --- |
| Overfitting por localidade granular | Localidades granulares ja foram removidas na Fase 2 revisada. |
| Discriminacao direta por sensiveis | `sexo`, `nacionalidade` e `estado_onde_nasceu` estao apenas em tabela de auditoria. |
| Discriminacao indireta por geografia | `regiao_reside` e a unica geografia direta; testar ablacao sem geografia na Fase 4. |
| Idade dominar decisoes | Usamos `faixa_etaria` em vez de idade bruta. |
| Importancia de arvore favorecer alta cardinalidade | Agregamos por variavel original e comparamos com metodos estatisticos. |
| Ranking tecnico conflitar com criterio etico | Alertas gerados automaticamente; priorizar conjunto balanceado se perda for aceitavel. |

## 9. Encaminhamento para a Fase 4

A Fase 4 deve:

1. usar `features_balanceadas` como conjunto principal;
2. comparar com `features_sem_sensiveis_sem_geografia` para medir dependencia de geografia;
3. usar `variaveis_auditoria_referencia` para cruzar erros do modelo com grupos sensiveis;
4. executar testes de ablacao conforme `docs/ASTERISCOS_DE_PERFORMANCE.md`;
5. definir o criterio numerico de baixa perda de performance com resultados reais de validacao cruzada.

### Testes de ablacao planejados

1. Modelo com `features_balanceadas` (completo menos sensiveis diretas);
2. Modelo sem geografia (`features_sem_sensiveis_sem_geografia`);
3. Modelo balanceado com geografia agregada (= `features_balanceadas`);
4. Comparacao de metricas: acuracia media, desvio padrao entre folds, estabilidade dos rankings.
"""

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "FASE3_SELECAO_ATRIBUTOS.md").write_text(
        content, encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Fase 3 — Iniciando analise e selecao de atributos...")

    # Load
    X, y, features, metadata_f2, feature_meta, audit = load_inputs()
    print(f"  Matriz: {X.shape[0]} linhas x {X.shape[1]} colunas")
    print(f"  Features: {len(features)}")

    # Create output dirs
    ARTIFACTS_F3.mkdir(parents=True, exist_ok=True)
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Frequency and variance
    print("  [1/7] Analise de frequencia e variancia...")
    freq_analysis = frequency_variance_analysis(X, features)

    # Step 2: Statistical ranking
    print("  [2/7] Ranking estatistico (mutual_info + chi2)...")
    stat_ranking = statistical_ranking(X, y, features)

    # Step 3: Tree importance
    print("  [3/7] Importancia por modelo de arvores (ExtraTrees, 500 arvores)...")
    tree_rank = tree_importance(X, y, features)

    # Merge rankings
    feature_ranking = stat_ranking.merge(tree_rank, on="feature")

    # Step 4: Aggregate by original variable
    print("  [4/7] Agregacao por variavel original...")
    var_ranking = aggregate_by_variable(feature_ranking, feature_meta)

    # Step 5: Ethical group analysis
    print("  [5/7] Analise etica por grupo...")
    group_importance = ethical_group_importance(feature_ranking, feature_meta)

    # Step 6: Generate candidate sets
    print("  [6/7] Gerando conjuntos candidatos...")
    candidates = generate_candidate_sets(features, feature_meta, audit)

    # Generate alerts
    alerts = generate_alerts(var_ranking, group_importance)
    for alert in alerts:
        print(f"    {alert}")

    # Step 7: Plots
    print("  [7/7] Gerando graficos...")
    plot_top_features(feature_ranking)
    plot_top_variables(var_ranking)
    plot_ethical_groups(group_importance)
    plot_cardinality_vs_importance(var_ranking)
    plot_candidate_comparison(candidates)

    # Save artifacts
    print("  Salvando artefatos...")
    feature_ranking.to_csv(ARTIFACTS_F3 / "ranking_features.csv", index=False)
    var_ranking.to_csv(ARTIFACTS_F3 / "ranking_variaveis_originais.csv", index=False)
    group_importance.to_csv(ARTIFACTS_F3 / "importancia_por_grupo_etico.csv", index=False)

    for name, df in candidates.items():
        df.to_csv(ARTIFACTS_F3 / f"{name}.csv", index=False)

    # Metadata
    metadata_f3 = {
        "fase": 3,
        "random_state": RANDOM_STATE,
        "input_matrix_shape": list(X.shape),
        "n_features": len(features),
        "n_near_constant": int(freq_analysis["is_near_constant"].sum()),
        "n_very_rare": int(freq_analysis["is_very_rare"].sum()),
        "tree_model": "ExtraTreesClassifier",
        "tree_n_estimators": 500,
        "statistical_methods": ["mutual_info_classif", "chi2"],
        "candidate_sets": {name: len(df) for name, df in candidates.items()},
        "alerts": alerts,
        "top5_variables_by_tree_importance": var_ranking.head(5)["variavel_original"].tolist(),
    }
    (ARTIFACTS_F3 / "metadata.json").write_text(
        json.dumps(metadata_f3, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write report
    print("  Escrevendo relatorio...")
    write_report(freq_analysis, feature_ranking, var_ranking, group_importance, candidates, alerts)

    print("\nFase 3 concluida!")
    print(f"  Artefatos: {ARTIFACTS_F3.relative_to(ROOT)}/")
    print(f"  Graficos:  {GRAFICOS_DIR.relative_to(ROOT)}/")
    print(f"  Relatorio: docs/FASE3_SELECAO_ATRIBUTOS.md")


if __name__ == "__main__":
    main()
