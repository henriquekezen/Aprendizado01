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
ARTIFACTS_F2 = ROOT / "artifacts" / "fase2_revisao"
ARTIFACTS_F3 = ROOT / "artifacts" / "fase3"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase4" / "lightgbm"
GRAFICOS_DIR = ROOT / "graficos" / "fase4" / "lightgbm"
DOCS_DIR = ROOT / "docs"
REPORT_PATH = DOCS_DIR / "FASE4_LIGHTGBM.md"

RANDOM_STATE = 42
N_SPLITS = 5
EXPERIMENT_NAME = "balanceado"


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


def load_inputs() -> tuple[sparse.csr_matrix, pd.Series, list[str], pd.DataFrame, pd.DataFrame]:
    X_all = sparse.load_npz(ARTIFACTS_F2 / "X_treino_balanceado.npz").tocsr()
    y = pd.read_csv(ARTIFACTS_F2 / "y_treino.csv").squeeze("columns").astype(int)
    all_features = pd.read_csv(ARTIFACTS_F2 / "features_balanceadas.csv")["feature"].tolist()
    selected_features = pd.read_csv(ARTIFACTS_F3 / "features_balanceadas.csv")["feature"].tolist()
    feature_metadata = pd.read_csv(ARTIFACTS_F2 / "feature_metadata.csv")
    audit = pd.read_csv(ARTIFACTS_F3 / "variaveis_auditoria_referencia.csv")

    feature_to_idx = {feature: idx for idx, feature in enumerate(all_features)}
    missing = [feature for feature in selected_features if feature not in feature_to_idx]
    if missing:
        raise ValueError(f"Features selecionadas ausentes na matriz: {missing[:10]}")

    indices = [feature_to_idx[feature] for feature in selected_features]
    X = X_all[:, indices]
    if X.shape[0] != len(y):
        raise ValueError(f"X e y desalinhados: {X.shape[0]} linhas vs {len(y)} alvos")
    if len(selected_features) != X.shape[1]:
        raise ValueError("Quantidade de features selecionadas nao bate com a matriz")
    if len(audit) != len(y):
        raise ValueError("Tabela de auditoria desalinhada com y")
    return X, y, selected_features, feature_metadata, audit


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
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[int]]:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    metrics_rows: list[dict] = []
    predictions_rows: list[pd.DataFrame] = []
    importance_sum = np.zeros(len(features), dtype=float)
    best_iterations: list[int] = []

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
    mean_importance = importance_sum / N_SPLITS
    return metrics, predictions, mean_importance, best_iterations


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
    ).sort_values("importancia_media_cv", ascending=False)
    importances = importances.merge(
        feature_metadata[
            [
                "feature_processada",
                "variavel_original",
                "tipo_tecnico",
                "grupo_etico",
                "uso_recomendado",
                "asterisco_performance",
            ]
        ],
        left_on="feature",
        right_on="feature_processada",
        how="left",
    ).drop(columns=["feature_processada"])

    variable_importances = (
        importances.groupby(["variavel_original", "grupo_etico", "asterisco_performance"])
        .agg(
            n_features=("feature", "count"),
            importancia_total=("importancia_media_cv", "sum"),
            importancia_media=("importancia_media_cv", "mean"),
        )
        .reset_index()
        .sort_values("importancia_total", ascending=False)
    )

    group_importances = (
        importances.groupby(["grupo_etico", "asterisco_performance"])
        .agg(
            n_features=("feature", "count"),
            importancia_total=("importancia_media_cv", "sum"),
            importancia_media=("importancia_media_cv", "mean"),
        )
        .reset_index()
        .sort_values("importancia_total", ascending=False)
    )
    return importances, variable_importances, group_importances


def audit_predictions(predictions: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    pred = predictions.merge(
        audit.reset_index().rename(columns={"index": "row_index"}),
        on="row_index",
        how="left",
    )
    audit_columns = [
        "sexo",
        "nacionalidade",
        "estado_onde_nasceu",
        "faixa_etaria",
        "regiao_reside",
        "mora_onde_nasceu",
        "trabalha_onde_reside",
    ]
    rows: list[dict] = []
    for column in audit_columns:
        if column not in pred.columns:
            continue
        for value, group in pred.groupby(column, dropna=False):
            y_true = group["y_true"]
            y_pred = group["y_pred"]
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            rows.append(
                {
                    "variavel_auditoria": column,
                    "grupo": "MISSING" if pd.isna(value) else str(value),
                    "n": int(len(group)),
                    "taxa_real_inadimplencia": round(float(y_true.mean()), 6),
                    "taxa_prevista_inadimplencia": round(float(y_pred.mean()), 6),
                    "accuracy": round(accuracy_score(y_true, y_pred), 6),
                    "recall_inadimplente": round(recall_score(y_true, y_pred, zero_division=0), 6),
                    "falso_positivo_pct": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 6),
                    "falso_negativo_pct": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 6),
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                }
            )
    return pd.DataFrame(rows).sort_values(["variavel_auditoria", "grupo"])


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
    ax.set_title("Matriz de Confusao Agregada - LightGBM")
    fig.tight_layout()
    path = GRAFICOS_DIR / "matriz_confusao.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_top_importances(importances: pd.DataFrame, n: int = 25) -> Path:
    top = importances.head(n).sort_values("importancia_media_cv")
    colors = np.where(top["asterisco_performance"].fillna(False), "#d95f02", "#7570b3")
    fig, ax = plt.subplots(figsize=(10, max(7, n * 0.32)))
    ax.barh(top["feature"], top["importancia_media_cv"], color=colors)
    ax.set_xlabel("Importancia media nos folds")
    ax.set_title(f"Top {n} Features - LightGBM")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#7570b3", label="Sem asterisco"),
            plt.Rectangle((0, 0), 1, 1, color="#d95f02", label="Com asterisco"),
        ],
        loc="lower right",
    )
    fig.tight_layout()
    path = GRAFICOS_DIR / "top_importancias.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_fold_accuracy(metrics: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=metrics, x="fold", y="accuracy", color="#7570b3", ax=ax)
    ax.axhline(metrics["accuracy"].mean(), color="#e41a1c", linestyle="--", label="Media")
    ax.set_ylim(max(0, metrics["accuracy"].min() - 0.03), min(1, metrics["accuracy"].max() + 0.03))
    ax.set_title("Acuracia por Fold - LightGBM")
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
    importances: pd.DataFrame,
    variable_importances: pd.DataFrame,
    group_importances: pd.DataFrame,
    audit_summary: pd.DataFrame,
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
    asterisk_importances = importances[importances["asterisco_performance"].fillna(False)].head(15)
    small_audit = audit_summary[audit_summary["n"] >= 50].copy()
    small_audit["gap_abs_accuracy_vs_global"] = (
        small_audit["accuracy"] - float(accuracy_row["media"])
    ).abs()
    audit_top_gaps = small_audit.sort_values("gap_abs_accuracy_vs_global", ascending=False).head(15)

    content = f"""# Fase 4 - LightGBM

## Objetivo

Treinar o baseline de boosting com LightGBM usando a mesma validacao cruzada estratificada em 5 blocos dos modelos anteriores. Cada registro e testado exatamente uma vez nas predicoes out-of-fold.

## Entradas

- `artifacts/fase2_revisao/X_treino_balanceado.npz`
- `artifacts/fase2_revisao/y_treino.csv`
- `artifacts/fase3/features_balanceadas.csv`
- `artifacts/fase2_revisao/feature_metadata.csv`
- `artifacts/fase3/variaveis_auditoria_referencia.csv`

## Configuracao

- Modelo: `LGBMClassifier`
- `n_estimators=1000`
- `learning_rate=0.05`
- `num_leaves=31`
- `min_child_samples=40`
- `subsample=0.85`
- `colsample_bytree=0.85`
- `reg_alpha=0.1`
- `reg_lambda=1.0`
- Early stopping: 50 rounds
- Folds: `{N_SPLITS}`
- `random_state={RANDOM_STATE}`
- Conjunto usado: `{EXPERIMENT_NAME}`

Variaveis sensiveis diretas nao entram no modelo. Elas foram usadas apenas para auditoria posterior das predicoes.

## Resultado Geral

Acuracia media: `{accuracy_row["media"]}`  
Desvio padrao da acuracia: `{accuracy_row["desvio_padrao"]}`  
Melhor iteracao media: `{round(float(np.mean(best_iterations)), 2)}`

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

As importancias sao medias das importancias aprendidas nos 5 folds. Elas indicam uso pelo modelo, nao causalidade.

### Top 20 Features por Importancia

{markdown_table(importances[["feature", "importancia_media_cv", "variavel_original", "grupo_etico", "asterisco_performance"]].head(20))}

### Top 15 Variaveis Originais

{markdown_table(variable_importances.head(15))}

### Importancia por Grupo Etico

{markdown_table(group_importances)}

### Features com Asterisco entre as maiores importancias

{markdown_table(asterisk_importances[["feature", "importancia_media_cv", "variavel_original", "grupo_etico"]])}

## Auditoria por Grupo

A auditoria cruza as predicoes out-of-fold com variaveis sensiveis/proxy mantidas fora do treinamento.

### Maiores diferencas absolutas de acuracia em relacao a media global

{markdown_table(audit_top_gaps[["variavel_auditoria", "grupo", "n", "accuracy", "taxa_real_inadimplencia", "taxa_prevista_inadimplencia", "recall_inadimplente", "falso_positivo_pct", "falso_negativo_pct", "gap_abs_accuracy_vs_global"]])}

## Graficos

{chart_list}

## Encaminhamento

- Este baseline testa boosting, que costuma ser mais forte em dados tabulares.
- O experimento sem geografia nao foi executado neste script, conforme decisao atual.
- `faixa_etaria`, `regiao_reside`, `mora_onde_nasceu` e `trabalha_onde_reside` continuam com asterisco de performance e devem ser reavaliadas em ablacoe/refining.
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

    X, y, features, feature_metadata, audit = load_inputs()
    metrics, predictions, mean_importance, best_iterations = run_cross_validation(X, y, features)
    metrics_summary = summarize_metrics(metrics)
    importances, variable_importances, group_importances = build_importances(
        features, mean_importance, feature_metadata
    )
    audit_summary = audit_predictions(predictions, audit)

    metrics.to_csv(ARTIFACTS_DIR / "metricas_cv.csv", index=False)
    metrics_summary.to_csv(ARTIFACTS_DIR / "metricas_resumo.csv", index=False)
    predictions.to_csv(ARTIFACTS_DIR / "predicoes_oof.csv", index=False)
    importances.to_csv(ARTIFACTS_DIR / "importancias_features.csv", index=False)
    variable_importances.to_csv(ARTIFACTS_DIR / "importancias_variaveis_originais.csv", index=False)
    group_importances.to_csv(ARTIFACTS_DIR / "importancias_por_grupo_etico.csv", index=False)
    audit_summary.to_csv(ARTIFACTS_DIR / "auditoria_por_grupo.csv", index=False)

    metadata = {
        "fase": 4,
        "modelo": "LGBMClassifier",
        "experimento": EXPERIMENT_NAME,
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "early_stopping_rounds": 50,
        "best_iterations": best_iterations,
        "input_shape": list(X.shape),
        "n_features": len(features),
        "final_model_trained_on_all_data": False,
        "sensitives_used_for_training": False,
        "lightgbm_version": lgb.__version__,
        "audit_columns": [
            "sexo",
            "nacionalidade",
            "estado_onde_nasceu",
            "faixa_etaria",
            "regiao_reside",
            "mora_onde_nasceu",
            "trabalha_onde_reside",
        ],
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
        importances,
        variable_importances,
        group_importances,
        audit_summary,
        best_iterations,
        chart_paths,
    )

    accuracy = metrics_summary.loc[metrics_summary["metrica"] == "accuracy"].iloc[0]
    print("Fase 4 - LightGBM concluida.")
    print(f"Acuracia media: {accuracy['media']} +/- {accuracy['desvio_padrao']}")
    print(f"Artefatos: {ARTIFACTS_DIR.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
