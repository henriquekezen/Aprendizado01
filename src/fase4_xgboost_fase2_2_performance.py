from __future__ import annotations

from pathlib import Path
import json
import textwrap
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_F2 = ROOT / "artifacts" / "fase2_2_performance"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase4" / "xgboost_fase2_2_performance"
GRAFICOS_DIR = ROOT / "graficos" / "fase4" / "xgboost_fase2_2_performance"
DOCS_DIR = ROOT / "docs"
REPORT_PATH = DOCS_DIR / "FASE4_XGBOOST_FASE2_2_PERFORMANCE.md"
LIGHTGBM_SUMMARY_PATH = ROOT / "artifacts" / "fase4" / "lightgbm_fase2_2_performance" / "metricas_resumo.csv"
FASE2_ORIGINAL_SUMMARY_PATH = ROOT / "artifacts" / "fase4" / "lightgbm_fase2_original" / "metricas_resumo.csv"

X_PATH = ARTIFACTS_F2 / "X_treino_performance_selecionado.npz"
Y_PATH = ARTIFACTS_F2 / "y_treino.csv"
FEATURES_PATH = ARTIFACTS_F2 / "features_performance_selecionadas.csv"
FEATURE_METADATA_PATH = ARTIFACTS_F2 / "feature_metadata_selecionado.csv"
SELECTED_VARIANT_PATH = ARTIFACTS_F2 / "selected_variant.json"

RANDOM_STATE = 42
N_SPLITS = 5
EXPERIMENT_NAME = "xgboost_fase2_2_performance_selected"


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    if df.empty:
        return "_Nenhum registro._"
    string_df = df.astype("object").where(pd.notna(df), "")
    headers = [str(column) for column in string_df.columns]
    rows = [[str(value) for value in row] for row in string_df.to_numpy()]
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(row) + " |" for row in rows],
        ]
    )


def load_inputs() -> tuple[sparse.csr_matrix, pd.Series, list[str], pd.DataFrame, dict[str, object]]:
    X = sparse.load_npz(X_PATH).tocsr()
    y = pd.read_csv(Y_PATH).squeeze("columns").astype(int)
    features = pd.read_csv(FEATURES_PATH)["feature"].tolist()
    feature_metadata = pd.read_csv(FEATURE_METADATA_PATH)
    selected_variant = json.loads(SELECTED_VARIANT_PATH.read_text(encoding="utf-8"))

    if X.shape[0] != len(y):
        raise ValueError(f"X e y desalinhados: {X.shape[0]} linhas vs {len(y)} alvos")
    if X.shape[1] != len(features):
        raise ValueError(f"X e features desalinhados: {X.shape[1]} colunas vs {len(features)} nomes")
    if len(feature_metadata) != len(features):
        raise ValueError("feature_metadata_selecionado desalinhado com features selecionadas")

    return X, y, features, feature_metadata, selected_variant


def build_model() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        gamma=0.0,
        tree_method="hist",
        early_stopping_rounds=50,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def run_cross_validation(
    X: sparse.csr_matrix,
    y: pd.Series,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[int]]:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    metrics_rows = []
    predictions_rows = []
    importance_sum = np.zeros(len(features), dtype=float)
    best_iterations = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        model = build_model()
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        best_iteration = int(getattr(model, "best_iteration", model.n_estimators))
        best_iterations.append(best_iteration)

        metrics_rows.append(
            {
                "experimento": EXPERIMENT_NAME,
                "fold": fold,
                "train_size": int(len(train_idx)),
                "test_size": int(len(test_idx)),
                "best_iteration": best_iteration,
                "accuracy": round(accuracy_score(y_test, y_pred), 6),
                "precision": round(precision_score(y_test, y_pred, zero_division=0), 6),
                "recall": round(recall_score(y_test, y_pred, zero_division=0), 6),
                "f1": round(f1_score(y_test, y_pred, zero_division=0), 6),
                "roc_auc": round(roc_auc_score(y_test, y_proba), 6),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
        predictions_rows.append(
            pd.DataFrame(
                {
                    "row_index": test_idx,
                    "fold": fold,
                    "y_true": y_test.to_numpy(),
                    "y_pred": y_pred,
                    "prob_inadimplente": y_proba,
                }
            )
        )
        importance_sum += model.feature_importances_

    metrics = pd.DataFrame(metrics_rows)
    predictions = (
        pd.concat(predictions_rows, ignore_index=True)
        .sort_values("row_index")
        .reset_index(drop=True)
    )
    return metrics, predictions, importance_sum / N_SPLITS, best_iterations


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        rows.append(
            {
                "experimento": EXPERIMENT_NAME,
                "metrica": metric,
                "media": round(float(metrics[metric].mean()), 6),
                "desvio_padrao": round(float(metrics[metric].std(ddof=1)), 6),
                "min": round(float(metrics[metric].min()), 6),
                "max": round(float(metrics[metric].max()), 6),
            }
        )
    return pd.DataFrame(rows)


def build_comparisons(metrics_summary: pd.DataFrame) -> pd.DataFrame:
    current = metrics_summary[["metrica", "media", "desvio_padrao"]].rename(
        columns={
            "media": "xgboost_media",
            "desvio_padrao": "xgboost_desvio",
        }
    )
    comparisons = current.copy()

    if LIGHTGBM_SUMMARY_PATH.exists():
        lightgbm = pd.read_csv(LIGHTGBM_SUMMARY_PATH)
        lightgbm = lightgbm[["metrica", "media", "desvio_padrao"]].rename(
            columns={
                "media": "lightgbm_fase2_2_media",
                "desvio_padrao": "lightgbm_fase2_2_desvio",
            }
        )
        comparisons = comparisons.merge(lightgbm, on="metrica", how="left")
        comparisons["delta_vs_lightgbm_fase2_2_pp"] = (
            (comparisons["xgboost_media"] - comparisons["lightgbm_fase2_2_media"]) * 100
        ).round(3)

    if FASE2_ORIGINAL_SUMMARY_PATH.exists():
        original = pd.read_csv(FASE2_ORIGINAL_SUMMARY_PATH)
        original = original[["metrica", "media", "desvio_padrao"]].rename(
            columns={
                "media": "lightgbm_fase2_0_media",
                "desvio_padrao": "lightgbm_fase2_0_desvio",
            }
        )
        comparisons = comparisons.merge(original, on="metrica", how="left")
        comparisons["delta_vs_lightgbm_fase2_0_pp"] = (
            (comparisons["xgboost_media"] - comparisons["lightgbm_fase2_0_media"]) * 100
        ).round(3)

    return comparisons


def build_importances(
    features: list[str],
    mean_importance: np.ndarray,
    feature_metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    importances = pd.DataFrame(
        {
            "feature": features,
            "importancia_media_cv": mean_importance,
        }
    )
    metadata = feature_metadata.rename(columns={"feature_processada": "feature"})
    importances = importances.merge(
        metadata[
            [
                "feature",
                "variavel_base",
                "origem",
                "grupo_risco_performance",
                "tipo_tecnico",
            ]
        ],
        on="feature",
        how="left",
    )
    importances = importances.sort_values("importancia_media_cv", ascending=False)

    variable_importances = (
        importances.groupby(["variavel_base", "origem", "grupo_risco_performance"])
        .agg(
            n_features=("feature", "count"),
            importancia_total=("importancia_media_cv", "sum"),
            importancia_media=("importancia_media_cv", "mean"),
        )
        .reset_index()
        .sort_values("importancia_total", ascending=False)
    )
    group_importances = (
        importances.groupby(["origem", "grupo_risco_performance"])
        .agg(
            n_features=("feature", "count"),
            importancia_total=("importancia_media_cv", "sum"),
            importancia_media=("importancia_media_cv", "mean"),
        )
        .reset_index()
        .sort_values("importancia_total", ascending=False)
    )
    return importances, variable_importances, group_importances


def plot_confusion_matrix(predictions: pd.DataFrame) -> Path:
    cm = confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["Bom pagador", "Inadimplente"],
        yticklabels=["Bom pagador", "Inadimplente"],
        ax=ax,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusao - XGBoost Fase 2.2")
    fig.tight_layout()
    path = GRAFICOS_DIR / "matriz_confusao.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_top_importances(importances: pd.DataFrame, n: int = 25) -> Path:
    top = importances.head(n).sort_values("importancia_media_cv")
    color_map = {
        "sensivel_direta": "#d73027",
        "geografia_granular": "#fc8d59",
        "geografia_proxy": "#fee090",
        "geografia": "#91bfdb",
        "idade_bruta": "#4575b4",
        "idade_transformada": "#74add1",
        "idade_faixa": "#abd9e9",
        "geografia_estabilidade": "#66bd63",
        "demais_variaveis": "#762a83",
    }
    colors = top["grupo_risco_performance"].map(color_map).fillna("#999999")
    fig, ax = plt.subplots(figsize=(10, max(7, n * 0.32)))
    ax.barh(top["feature"], top["importancia_media_cv"], color=colors)
    ax.set_xlabel("Importancia media nos folds")
    ax.set_title(f"Top {n} Features - XGBoost Fase 2.2")
    fig.tight_layout()
    path = GRAFICOS_DIR / "top_importancias.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_fold_accuracy(metrics: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=metrics, x="fold", y="accuracy", color="#762a83", ax=ax)
    ax.axhline(metrics["accuracy"].mean(), color="#1a1a1a", linestyle="--", label="Media")
    ax.set_ylim(max(0, metrics["accuracy"].min() - 0.03), min(1, metrics["accuracy"].max() + 0.03))
    ax.set_title("Acuracia por Fold - XGBoost Fase 2.2")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy")
    ax.legend()
    fig.tight_layout()
    path = GRAFICOS_DIR / "acuracia_por_fold.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_report(
    selected_variant: dict[str, object],
    metrics: pd.DataFrame,
    metrics_summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    importances: pd.DataFrame,
    variable_importances: pd.DataFrame,
    group_importances: pd.DataFrame,
    best_iterations: list[int],
    chart_paths: list[Path],
) -> None:
    accuracy_row = metrics_summary.loc[metrics_summary["metrica"] == "accuracy"].iloc[0]
    cm = confusion_matrix(
        pd.read_csv(ARTIFACTS_DIR / "predicoes_oof.csv")["y_true"],
        pd.read_csv(ARTIFACTS_DIR / "predicoes_oof.csv")["y_pred"],
        labels=[0, 1],
    )
    chart_list = "\n".join(f"- `{path.relative_to(ROOT).as_posix()}`" for path in chart_paths)
    variant_name = selected_variant.get("selected_variant", "desconhecida")
    search_path = ARTIFACTS_DIR / "busca_rapida_hiperparametros.csv"
    search_summary = pd.read_csv(search_path) if search_path.exists() else pd.DataFrame()

    content = f"""# Fase 4 - XGBoost com Fase 2.2 Performance First

## Objetivo

Testar XGBoost usando a variante selecionada da Fase 2.2. O objetivo e comparar um segundo modelo robusto de boosting contra o LightGBM ja executado.

## Entradas

- `artifacts/fase2_2_performance/X_treino_performance_selecionado.npz`
- `artifacts/fase2_2_performance/y_treino.csv`
- `artifacts/fase2_2_performance/features_performance_selecionadas.csv`
- `artifacts/fase2_2_performance/feature_metadata_selecionado.csv`
- `artifacts/fase2_2_performance/selected_variant.json`

## Configuracao

- Modelo: `XGBClassifier`
- `n_estimators=1000`
- `learning_rate=0.05`
- `max_depth=3`
- `min_child_weight=1`
- `subsample=0.9`
- `colsample_bytree=0.9`
- Regularizacao: `reg_alpha=0.0`, `reg_lambda=1.0`
- Early stopping: 50 rounds
- Folds: `{N_SPLITS}`
- `random_state={RANDOM_STATE}`
- Variante usada: `{variant_name}`

## Resultado Geral

Acuracia media: `{accuracy_row["media"]}`  
Desvio padrao da acuracia: `{accuracy_row["desvio_padrao"]}`  
Melhor iteracao media: `{round(float(np.mean(best_iterations)), 2)}`

### Comparacoes

{markdown_table(comparisons)}

### Busca Rapida de Hiperparametros

{markdown_table(search_summary)}

### Metricas por Fold

{markdown_table(metrics)}

### Resumo das Metricas

{markdown_table(metrics_summary)}

## Matriz de Confusao Agregada

| Real \\ Predito | Bom pagador | Inadimplente |
| --- | --- | --- |
| Bom pagador | {int(cm[0, 0])} | {int(cm[0, 1])} |
| Inadimplente | {int(cm[1, 0])} | {int(cm[1, 1])} |

## Importancias

### Top 20 Features por Importancia

{markdown_table(importances[["feature", "importancia_media_cv", "variavel_base", "origem", "grupo_risco_performance"]].head(20))}

### Top 15 Variaveis Base

{markdown_table(variable_importances.head(15))}

### Importancia por Grupo

{markdown_table(group_importances)}

## Graficos

{chart_list}

## Observacao

Este experimento continua sendo performance-first. A matriz selecionada ainda pode conter variaveis sensiveis, geografia granular e proxies fortes; portanto, o resultado e competitivo/diagnostico, nao uma decisao etica final.
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message=".*use_label_encoder.*",
        category=UserWarning,
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, features, feature_metadata, selected_variant = load_inputs()
    metrics, predictions, mean_importance, best_iterations = run_cross_validation(X, y, features)
    metrics_summary = summarize_metrics(metrics)
    comparisons = build_comparisons(metrics_summary)
    importances, variable_importances, group_importances = build_importances(
        features,
        mean_importance,
        feature_metadata,
    )

    metrics.to_csv(ARTIFACTS_DIR / "metricas_cv.csv", index=False)
    metrics_summary.to_csv(ARTIFACTS_DIR / "metricas_resumo.csv", index=False)
    comparisons.to_csv(ARTIFACTS_DIR / "comparacoes.csv", index=False)
    predictions.to_csv(ARTIFACTS_DIR / "predicoes_oof.csv", index=False)
    importances.to_csv(ARTIFACTS_DIR / "importancias_features.csv", index=False)
    variable_importances.to_csv(ARTIFACTS_DIR / "importancias_variaveis_base.csv", index=False)
    group_importances.to_csv(ARTIFACTS_DIR / "importancias_por_grupo.csv", index=False)

    metadata = {
        "fase": 4,
        "modelo": "XGBClassifier",
        "experimento": EXPERIMENT_NAME,
        "selected_variant": selected_variant.get("selected_variant"),
        "performance_first": True,
        "ethical_final_model": False,
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_child_weight": 1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "early_stopping_rounds": 50,
        "best_iterations": best_iterations,
        "input_shape": list(X.shape),
        "n_features": len(features),
        "final_model_trained_on_all_data": False,
        "sensitives_may_be_present": True,
        "xgboost_version": xgb.__version__,
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    chart_paths = [
        plot_confusion_matrix(predictions),
        plot_top_importances(importances),
        plot_fold_accuracy(metrics),
    ]
    write_report(
        selected_variant,
        metrics,
        metrics_summary,
        comparisons,
        importances,
        variable_importances,
        group_importances,
        best_iterations,
        chart_paths,
    )

    accuracy = metrics_summary.loc[metrics_summary["metrica"] == "accuracy"].iloc[0]
    print("Fase 4 - XGBoost Fase 2.2 performance concluida.")
    print(f"Acuracia media: {accuracy['media']} +/- {accuracy['desvio_padrao']}")
    print(f"Artefatos: {ARTIFACTS_DIR.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
