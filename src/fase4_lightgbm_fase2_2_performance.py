from __future__ import annotations

from pathlib import Path
import json
import textwrap
import warnings

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
ARTIFACTS_DIR = ROOT / "artifacts" / "fase4" / "lightgbm_fase2_2_performance"
GRAFICOS_DIR = ROOT / "graficos" / "fase4" / "lightgbm_fase2_2_performance"
DOCS_DIR = ROOT / "docs"
REPORT_PATH = DOCS_DIR / "FASE4_LIGHTGBM_FASE2_2_PERFORMANCE.md"
BASELINE_SUMMARY_PATH = ROOT / "artifacts" / "fase4" / "lightgbm_fase2_original" / "metricas_resumo.csv"
SELECTED_X_PATH = ARTIFACTS_F2 / "X_treino_performance_selecionado.npz"
SELECTED_FEATURES_PATH = ARTIFACTS_F2 / "features_performance_selecionadas.csv"
SELECTED_FEATURE_METADATA_PATH = ARTIFACTS_F2 / "feature_metadata_selecionado.csv"
SELECTED_METADATA_PATH = ARTIFACTS_F2 / "selected_variant.json"

RANDOM_STATE = 42
N_SPLITS = 5
EXPERIMENT_NAME = "fase2_2_performance_first"

VARIANT_DESCRIPTIONS = {
    "all_fase2_2": "Todas as features da Fase 2.2.",
    "original_only_inside_2_2": "Somente features equivalentes a Fase 2.0 dentro da matriz 2.2.",
    "original_plus_engineered_core": "Fase 2.0 + features engenheiradas de renda, contato, cartoes, contas e faltantes.",
    "drop_engineered_age_geo": "Todas as features, exceto derivadas novas de idade e geografia/estabilidade.",
    "drop_contact_bins": "Todas as features, exceto bins redundantes de telefone/email.",
    "drop_engineered_logs_flags": "Todas as features, exceto log1p/flags p99 das features engenheiradas.",
}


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


def load_inputs() -> tuple[sparse.csr_matrix, pd.Series, list[str], pd.DataFrame]:
    X = sparse.load_npz(ARTIFACTS_F2 / "X_treino_performance.npz").tocsr()
    y = pd.read_csv(ARTIFACTS_F2 / "y_treino.csv").squeeze("columns").astype(int)
    features = pd.read_csv(ARTIFACTS_F2 / "features_performance.csv")["feature"].tolist()
    feature_metadata = pd.read_csv(ARTIFACTS_F2 / "feature_metadata.csv")
    if X.shape[0] != len(y):
        raise ValueError(f"X e y desalinhados: {X.shape[0]} linhas vs {len(y)} alvos")
    if X.shape[1] != len(features):
        raise ValueError(f"X e features desalinhados: {X.shape[1]} colunas vs {len(features)} nomes")
    if len(feature_metadata) != len(features):
        raise ValueError("feature_metadata desalinhado com features_performance")
    return X, y, features, feature_metadata


def build_model() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=40,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


def run_cross_validation(
    X: sparse.csr_matrix,
    y: pd.Series,
    features: list[str],
    experiment_name: str = EXPERIMENT_NAME,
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
            eval_metric="binary_logloss",
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        y_proba = model.predict_proba(X_test, validate_features=False)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        best_iteration = int(model.best_iteration_ or model.n_estimators)
        best_iterations.append(best_iteration)
        metrics_rows.append(
            {
                "experimento": EXPERIMENT_NAME,
                "variante": experiment_name,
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
                "variante": metrics["variante"].iloc[0],
                "metrica": metric,
                "media": round(float(metrics[metric].mean()), 6),
                "desvio_padrao": round(float(metrics[metric].std(ddof=1)), 6),
                "min": round(float(metrics[metric].min()), 6),
                "max": round(float(metrics[metric].max()), 6),
            }
        )
    return pd.DataFrame(rows)


def build_variant_masks(feature_metadata: pd.DataFrame) -> dict[str, np.ndarray]:
    origin = feature_metadata["origem"]
    risk = feature_metadata["grupo_risco_performance"]
    variable = feature_metadata["variavel_base"]
    technical_type = feature_metadata["tipo_tecnico"]

    engineered_all = origin == "engenheirada_fase2_2"
    engineered_core = engineered_all & (risk == "demais_variaveis")
    engineered_age_geo = engineered_all & (risk != "demais_variaveis")
    redundant_contact = variable.isin(["tel_residencial_bin", "tel_trabalho_bin", "email_bin"])
    engineered_logs_flags = engineered_all & technical_type.isin(["log1p", "flag_p99"])

    return {
        "all_fase2_2": np.ones(len(feature_metadata), dtype=bool),
        "original_only_inside_2_2": (origin == "original_fase2_0").to_numpy(),
        "original_plus_engineered_core": ((origin == "original_fase2_0") | engineered_core).to_numpy(),
        "drop_engineered_age_geo": (~engineered_age_geo).to_numpy(),
        "drop_contact_bins": (~redundant_contact).to_numpy(),
        "drop_engineered_logs_flags": (~engineered_logs_flags).to_numpy(),
    }


def evaluate_variants(
    X: sparse.csr_matrix,
    y: pd.Series,
    features: list[str],
    feature_metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, list[str], pd.DataFrame, pd.DataFrame, np.ndarray, list[int], pd.DataFrame]]]:
    results = {}
    rows = []
    for variant_name, mask in build_variant_masks(feature_metadata).items():
        variant_features = [feature for feature, keep in zip(features, mask) if keep]
        metrics, predictions, mean_importance, best_iterations = run_cross_validation(
            X[:, mask],
            y,
            variant_features,
            experiment_name=variant_name,
        )
        metrics_summary = summarize_metrics(metrics)
        results[variant_name] = (
            mask,
            variant_features,
            metrics,
            predictions,
            mean_importance,
            best_iterations,
            metrics_summary,
        )
        accuracy = metrics_summary.loc[metrics_summary["metrica"] == "accuracy"].iloc[0]
        roc_auc = metrics_summary.loc[metrics_summary["metrica"] == "roc_auc"].iloc[0]
        f1 = metrics_summary.loc[metrics_summary["metrica"] == "f1"].iloc[0]
        rows.append(
            {
                "variante": variant_name,
                "descricao": VARIANT_DESCRIPTIONS[variant_name],
                "n_features": int(mask.sum()),
                "accuracy_media": accuracy["media"],
                "accuracy_desvio": accuracy["desvio_padrao"],
                "roc_auc_media": roc_auc["media"],
                "f1_media": f1["media"],
            }
        )

    variant_summary = (
        pd.DataFrame(rows)
        .sort_values(["accuracy_media", "roc_auc_media"], ascending=False)
        .reset_index(drop=True)
    )
    return variant_summary, results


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


def baseline_comparison(metrics_summary: pd.DataFrame) -> pd.DataFrame:
    if not BASELINE_SUMMARY_PATH.exists():
        return pd.DataFrame()
    baseline = pd.read_csv(BASELINE_SUMMARY_PATH)
    current = metrics_summary[["metrica", "media", "desvio_padrao"]].rename(
        columns={
            "media": "fase2_2_media",
            "desvio_padrao": "fase2_2_desvio",
        }
    )
    baseline = baseline[["metrica", "media", "desvio_padrao"]].rename(
        columns={
            "media": "fase2_0_media",
            "desvio_padrao": "fase2_0_desvio",
        }
    )
    comparison = current.merge(baseline, on="metrica", how="left")
    comparison["delta_pontos_percentuais"] = (
        (comparison["fase2_2_media"] - comparison["fase2_0_media"]) * 100
    ).round(3)
    return comparison


def write_selected_variant_artifacts(
    X: sparse.csr_matrix,
    primary_mask: np.ndarray,
    primary_features: list[str],
    primary_metadata: pd.DataFrame,
    primary_variant: str,
    variant_summary: pd.DataFrame,
    metrics_summary: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    sparse.save_npz(SELECTED_X_PATH, X[:, primary_mask].tocsr())
    pd.DataFrame({"feature": primary_features}).to_csv(SELECTED_FEATURES_PATH, index=False)
    primary_metadata.to_csv(SELECTED_FEATURE_METADATA_PATH, index=False)

    selected_metadata = {
        "selected_variant": primary_variant,
        "selection_rule": "maior accuracy_media em validacao cruzada estratificada de 5 folds; roc_auc usado como desempate",
        "n_features": len(primary_features),
        "input_shape": [int(X.shape[0]), int(len(primary_features))],
        "performance_first": True,
        "ethical_final_model": False,
        "variant_summary": variant_summary.to_dict(orient="records"),
        "metrics_summary": metrics_summary.to_dict(orient="records"),
        "comparison_against_fase2_0": comparison.to_dict(orient="records"),
    }
    SELECTED_METADATA_PATH.write_text(
        json.dumps(selected_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def plot_confusion_matrix(predictions: pd.DataFrame) -> Path:
    cm = confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Bom pagador", "Inadimplente"],
        yticklabels=["Bom pagador", "Inadimplente"],
        ax=ax,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusao - LightGBM Fase 2.2")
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
        "demais_variaveis": "#1a9850",
    }
    colors = top["grupo_risco_performance"].map(color_map).fillna("#999999")
    fig, ax = plt.subplots(figsize=(10, max(7, n * 0.32)))
    ax.barh(top["feature"], top["importancia_media_cv"], color=colors)
    ax.set_xlabel("Importancia media nos folds")
    ax.set_title(f"Top {n} Features - LightGBM Fase 2.2")
    fig.tight_layout()
    path = GRAFICOS_DIR / "top_importancias.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_fold_accuracy(metrics: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=metrics, x="fold", y="accuracy", color="#1a9850", ax=ax)
    ax.axhline(metrics["accuracy"].mean(), color="#1a1a1a", linestyle="--", label="Media")
    ax.set_ylim(max(0, metrics["accuracy"].min() - 0.03), min(1, metrics["accuracy"].max() + 0.03))
    ax.set_title("Acuracia por Fold - LightGBM Fase 2.2")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy")
    ax.legend()
    fig.tight_layout()
    path = GRAFICOS_DIR / "acuracia_por_fold.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_report(
    metrics: pd.DataFrame,
    metrics_summary: pd.DataFrame,
    variant_summary: pd.DataFrame,
    primary_variant: str,
    comparison: pd.DataFrame,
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
    content = f"""# Fase 4 - LightGBM com Fase 2.2 Performance First

## Objetivo

Testar LightGBM usando a matriz criada na Fase 2.2. Este experimento mede se a engenharia de atributos performance-first melhora a trilha competitiva baseada na Fase 2.0.

## Entradas

- `artifacts/fase2_2_performance/X_treino_performance.npz`
- `artifacts/fase2_2_performance/y_treino.csv`
- `artifacts/fase2_2_performance/features_performance.csv`
- `artifacts/fase2_2_performance/feature_metadata.csv`

## Configuracao

- Modelo: `LGBMClassifier`
- `n_estimators=1000`
- `learning_rate=0.05`
- `num_leaves=31`
- Early stopping: 50 rounds
- Folds: `{N_SPLITS}`
- `random_state={RANDOM_STATE}`
- Conjunto usado: `{EXPERIMENT_NAME}`
- Variante principal: `{primary_variant}`

## Resultado Geral

Acuracia media: `{accuracy_row["media"]}`  
Desvio padrao da acuracia: `{accuracy_row["desvio_padrao"]}`  
Melhor iteracao media: `{round(float(np.mean(best_iterations)), 2)}`

### Variantes Testadas

{markdown_table(variant_summary)}

### Comparacao Contra LightGBM Fase 2.0

{markdown_table(comparison)}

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

Este experimento e performance-first. Ele pode usar variaveis sensiveis, geografia granular e proxies fortes. O resultado deve orientar otimizacao competitiva, nao decisao etica final.

A matriz completa da Fase 2.2 continua salva. A variante principal apenas seleciona quais colunas entram neste LightGBM especifico.
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names.*",
        category=UserWarning,
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, features, feature_metadata = load_inputs()
    variant_summary, variant_results = evaluate_variants(X, y, features, feature_metadata)
    primary_variant = str(variant_summary.iloc[0]["variante"])
    (
        primary_mask,
        primary_features,
        metrics,
        predictions,
        mean_importance,
        best_iterations,
        metrics_summary,
    ) = variant_results[primary_variant]
    primary_metadata = feature_metadata.loc[primary_mask].reset_index(drop=True)
    comparison = baseline_comparison(metrics_summary)
    importances, variable_importances, group_importances = build_importances(
        primary_features,
        mean_importance,
        primary_metadata,
    )
    write_selected_variant_artifacts(
        X=X,
        primary_mask=primary_mask,
        primary_features=primary_features,
        primary_metadata=primary_metadata,
        primary_variant=primary_variant,
        variant_summary=variant_summary,
        metrics_summary=metrics_summary,
        comparison=comparison,
    )

    pd.DataFrame({"feature": primary_features}).to_csv(
        ARTIFACTS_DIR / "features_variante_principal.csv",
        index=False,
    )
    variant_summary.to_csv(ARTIFACTS_DIR / "metricas_variantes.csv", index=False)
    metrics.to_csv(ARTIFACTS_DIR / "metricas_cv.csv", index=False)
    metrics_summary.to_csv(ARTIFACTS_DIR / "metricas_resumo.csv", index=False)
    comparison.to_csv(ARTIFACTS_DIR / "comparacao_fase2_0.csv", index=False)
    predictions.to_csv(ARTIFACTS_DIR / "predicoes_oof.csv", index=False)
    importances.to_csv(ARTIFACTS_DIR / "importancias_features.csv", index=False)
    variable_importances.to_csv(ARTIFACTS_DIR / "importancias_variaveis_base.csv", index=False)
    group_importances.to_csv(ARTIFACTS_DIR / "importancias_por_grupo.csv", index=False)

    metadata = {
        "fase": 4,
        "modelo": "LGBMClassifier",
        "experimento": EXPERIMENT_NAME,
        "primary_variant": primary_variant,
        "variant_descriptions": VARIANT_DESCRIPTIONS,
        "performance_first": True,
        "ethical_final_model": False,
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "early_stopping_rounds": 50,
        "best_iterations": best_iterations,
        "input_shape_full_matrix": list(X.shape),
        "n_features_full_matrix": len(features),
        "input_shape_primary_variant": [int(X.shape[0]), int(len(primary_features))],
        "n_features_primary_variant": len(primary_features),
        "final_model_trained_on_all_data": False,
        "sensitives_may_be_present": True,
        "lightgbm_version": lgb.__version__,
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
        metrics,
        metrics_summary,
        variant_summary,
        primary_variant,
        comparison,
        importances,
        variable_importances,
        group_importances,
        best_iterations,
        chart_paths,
    )

    accuracy = metrics_summary.loc[metrics_summary["metrica"] == "accuracy"].iloc[0]
    print("Fase 4 - LightGBM Fase 2.2 performance concluida.")
    print(f"Acuracia media: {accuracy['media']} +/- {accuracy['desvio_padrao']}")
    print(f"Artefatos: {ARTIFACTS_DIR.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
