from __future__ import annotations

from pathlib import Path
import json
import textwrap

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_F2 = ROOT / "artifacts" / "fase2"
ARTIFACTS_F4_LGBM = ROOT / "artifacts" / "fase4" / "lightgbm_fase2_original"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase5" / "xgboost_fase2_0_original"
SUBMISSIONS_DIR = ROOT / "submissions"
DOCS_DIR = ROOT / "docs"

TRAIN_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
EXAMPLE_SUBMISSION_PATH = DATA_DIR / "exemplo_arquivo_respostas.csv"
REPORT_PATH = DOCS_DIR / "FASE5_SUBMISSAO_XGBOOST_FASE2_0.md"

PREPROCESSOR_PATH = ARTIFACTS_F2 / "preprocessador.joblib"
X_TRAIN_PATH = ARTIFACTS_F2 / "X_treino_processado.npz"
Y_TRAIN_PATH = ARTIFACTS_F2 / "y_treino.csv"
FEATURES_PATH = ARTIFACTS_F2 / "features_processadas.csv"
LGBM_METRICS_PATH = ARTIFACTS_F4_LGBM / "metricas_resumo.csv"

MODEL_PATH = ARTIFACTS_DIR / "modelo_final_xgboost_fase2_0.joblib"
CV_METRICS_PATH = ARTIFACTS_DIR / "metricas_cv.csv"
CV_SUMMARY_PATH = ARTIFACTS_DIR / "metricas_resumo.csv"
PROBABILITIES_PATH = ARTIFACTS_DIR / "probabilidades_teste.csv"
TRAIN_PREDICTIONS_PATH = ARTIFACTS_DIR / "predicoes_treino_in_sample.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
SUBMISSION_PATH = SUBMISSIONS_DIR / "submissao_xgboost_fase2_0_original.csv"

TARGET = "inadimplente"
ID_COL = "id_solicitante"
RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD = 0.5


def markdown_table(df: pd.DataFrame) -> str:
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


def find_test_path() -> Path:
    candidates = [
        path
        for path in DATA_DIR.glob("*.csv")
        if path.name not in {TRAIN_PATH.name, EXAMPLE_SUBMISSION_PATH.name}
    ]
    if len(candidates) != 1:
        names = [path.name for path in candidates]
        raise ValueError(f"Esperava exatamente 1 CSV de teste em data/. Encontrados: {names}")
    return candidates[0]


def load_inputs() -> tuple[sparse.csr_matrix, pd.Series, pd.DataFrame, pd.DataFrame, Path, list[str]]:
    test_path = find_test_path()
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(test_path)
    example = pd.read_csv(EXAMPLE_SUBMISSION_PATH)

    expected_test_columns = train.drop(columns=[TARGET]).columns.tolist()
    if test.columns.tolist() != expected_test_columns:
        missing = sorted(set(expected_test_columns) - set(test.columns))
        extra = sorted(set(test.columns) - set(expected_test_columns))
        raise ValueError(f"Colunas do teste invalidas. Faltando={missing}; extras={extra}")
    if example.columns.tolist() != [ID_COL, TARGET]:
        raise ValueError("O exemplo de submissao nao tem as colunas esperadas.")
    if test[ID_COL].tolist() != example[ID_COL].tolist():
        raise ValueError("Ids do teste nao batem com o exemplo de submissao.")

    X_train = sparse.load_npz(X_TRAIN_PATH).tocsr()
    y = pd.read_csv(Y_TRAIN_PATH).squeeze("columns").astype(int)
    features = pd.read_csv(FEATURES_PATH)["feature"].tolist()
    if X_train.shape[0] != len(y):
        raise ValueError("X_treino_processado e y_treino estao desalinhados.")
    if X_train.shape[1] != len(features):
        raise ValueError("X_treino_processado e features_processadas estao desalinhados.")

    return X_train, y, test, example, test_path, features


def build_cv_model() -> xgb.XGBClassifier:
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


def build_final_model(n_estimators: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        gamma=0.0,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def run_cross_validation(X: sparse.csr_matrix, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    metrics_rows = []
    prediction_rows = []
    best_iterations = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y), start=1):
        model = build_cv_model()
        model.fit(
            X[train_idx],
            y.iloc[train_idx],
            eval_set=[(X[valid_idx], y.iloc[valid_idx])],
            verbose=False,
        )
        proba = model.predict_proba(X[valid_idx])[:, 1]
        pred = (proba >= THRESHOLD).astype(int)
        best_iteration = int(getattr(model, "best_iteration", model.n_estimators))
        best_iterations.append(best_iteration)

        metrics_rows.append(
            {
                "fold": fold,
                "best_iteration": best_iteration,
                "accuracy": round(float(accuracy_score(y.iloc[valid_idx], pred)), 6),
                "precision": round(float(precision_score(y.iloc[valid_idx], pred, zero_division=0)), 6),
                "recall": round(float(recall_score(y.iloc[valid_idx], pred, zero_division=0)), 6),
                "f1": round(float(f1_score(y.iloc[valid_idx], pred, zero_division=0)), 6),
                "roc_auc": round(float(roc_auc_score(y.iloc[valid_idx], proba)), 6),
            }
        )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "row_index": valid_idx,
                    "fold": fold,
                    "y_true": y.iloc[valid_idx].to_numpy(),
                    "y_pred": pred,
                    "prob_inadimplente": proba,
                }
            )
        )

    metrics = pd.DataFrame(metrics_rows)
    predictions = (
        pd.concat(prediction_rows, ignore_index=True)
        .sort_values("row_index")
        .reset_index(drop=True)
    )
    return metrics, predictions, best_iterations


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        rows.append(
            {
                "metrica": metric,
                "media": round(float(metrics[metric].mean()), 6),
                "desvio_padrao": round(float(metrics[metric].std(ddof=1)), 6),
                "min": round(float(metrics[metric].min()), 6),
                "max": round(float(metrics[metric].max()), 6),
            }
        )
    return pd.DataFrame(rows)


def compare_against_lightgbm(metrics_summary: pd.DataFrame) -> pd.DataFrame:
    if not LGBM_METRICS_PATH.exists():
        return pd.DataFrame()
    current = metrics_summary[["metrica", "media", "desvio_padrao"]].rename(
        columns={
            "media": "xgboost_media",
            "desvio_padrao": "xgboost_desvio",
        }
    )
    lgbm = pd.read_csv(LGBM_METRICS_PATH)
    lgbm = lgbm[["metrica", "media", "desvio_padrao"]].rename(
        columns={
            "media": "lightgbm_2_0_media",
            "desvio_padrao": "lightgbm_2_0_desvio",
        }
    )
    comparison = current.merge(lgbm, on="metrica", how="left")
    comparison["delta_vs_lightgbm_2_0_pp"] = (
        (comparison["xgboost_media"] - comparison["lightgbm_2_0_media"]) * 100
    ).round(3)
    return comparison


def summarize_probabilities(probabilities: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "estatistica": ["min", "p25", "media", "mediana", "p75", "max"],
            "valor": [
                round(float(np.min(probabilities)), 6),
                round(float(np.quantile(probabilities, 0.25)), 6),
                round(float(np.mean(probabilities)), 6),
                round(float(np.median(probabilities)), 6),
                round(float(np.quantile(probabilities, 0.75)), 6),
                round(float(np.max(probabilities)), 6),
            ],
        }
    )


def train_in_sample_metrics(y: pd.Series, train_proba: np.ndarray, train_pred: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metrica": "accuracy", "valor": round(float(accuracy_score(y, train_pred)), 6)},
            {"metrica": "precision", "valor": round(float(precision_score(y, train_pred, zero_division=0)), 6)},
            {"metrica": "recall", "valor": round(float(recall_score(y, train_pred, zero_division=0)), 6)},
            {"metrica": "f1", "valor": round(float(f1_score(y, train_pred, zero_division=0)), 6)},
            {"metrica": "roc_auc", "valor": round(float(roc_auc_score(y, train_proba)), 6)},
        ]
    )


def transform_test(test: pd.DataFrame) -> sparse.csr_matrix:
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return preprocessor.transform(test).tocsr()


def write_report(
    test_path: Path,
    n_estimators: int,
    X_train_shape: tuple[int, int],
    X_test_shape: tuple[int, int],
    cv_metrics: pd.DataFrame,
    cv_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    submission: pd.DataFrame,
    prediction_summary: pd.DataFrame,
    probability_summary: pd.DataFrame,
    in_sample_metrics: pd.DataFrame,
) -> None:
    content = f"""# Fase 5 - Submissao XGBoost Fase 2.0 Original

## Objetivo

Gerar uma submissao usando XGBoost sobre a base bruta/original da Fase 2.0, para comparar contra o LightGBM 2.0.

## Entrada

- Treino processado: `artifacts/fase2/X_treino_processado.npz`
- Teste bruto: `{test_path.relative_to(ROOT).as_posix()}`
- Preprocessador: `artifacts/fase2/preprocessador.joblib`
- Features: `artifacts/fase2/features_processadas.csv`

## Modelo Final

- Modelo: `XGBClassifier`
- Base: Fase 2.0 original
- Features usadas: `{X_train_shape[1]}`
- Linhas de treino: `{X_train_shape[0]}`
- Linhas de teste: `{X_test_shape[0]}`
- `n_estimators`: `{n_estimators}`
- `learning_rate`: `0.05`
- `max_depth`: `3`
- Threshold de classificacao: `{THRESHOLD}`

`n_estimators` foi definido pela media das melhores iteracoes na validacao cruzada deste proprio XGBoost 2.0.

## Validacao Cruzada XGBoost 2.0

{markdown_table(cv_summary)}

### Por Fold

{markdown_table(cv_metrics)}

## Comparacao Interna Contra LightGBM 2.0

{markdown_table(comparison)}

## Saidas

- Submissao: `submissions/submissao_xgboost_fase2_0_original.csv`
- Modelo final: `artifacts/fase5/xgboost_fase2_0_original/modelo_final_xgboost_fase2_0.joblib`
- Probabilidades: `artifacts/fase5/xgboost_fase2_0_original/probabilidades_teste.csv`
- Metadata: `artifacts/fase5/xgboost_fase2_0_original/metadata.json`

## Distribuicao das Predicoes no Teste

{markdown_table(prediction_summary)}

## Resumo das Probabilidades no Teste

{markdown_table(probability_summary)}

## Metricas In-sample no Treino

{markdown_table(in_sample_metrics)}

As metricas in-sample nao estimam performance real. A referencia honesta continua sendo a validacao cruzada.

## Amostra da Submissao

{markdown_table(submission.head(10))}

## Observacao

Esta submissao usa a trilha bruta da Fase 2.0. Ela pode conter variaveis sensiveis, geografia granular e proxies fortes.
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y, test, example, test_path, features = load_inputs()
    X_test = transform_test(test)
    if X_test.shape[1] != len(features):
        raise ValueError("Matriz de teste desalinhada com features_processadas.csv.")

    cv_metrics, cv_predictions, best_iterations = run_cross_validation(X_train, y)
    cv_summary = summarize_metrics(cv_metrics)
    comparison = compare_against_lightgbm(cv_summary)
    n_estimators = int(round(float(np.mean(best_iterations))))

    final_model = build_final_model(n_estimators=n_estimators)
    final_model.fit(X_train, y)

    test_proba = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= THRESHOLD).astype(int)
    train_proba = final_model.predict_proba(X_train)[:, 1]
    train_pred = (train_proba >= THRESHOLD).astype(int)

    submission = pd.DataFrame({ID_COL: example[ID_COL], TARGET: test_pred})
    probabilities = pd.DataFrame(
        {
            ID_COL: example[ID_COL],
            "prob_inadimplente": test_proba,
            TARGET: test_pred,
        }
    )
    prediction_summary = (
        submission[TARGET]
        .value_counts()
        .sort_index()
        .rename_axis(TARGET)
        .reset_index(name="quantidade")
    )
    prediction_summary["percentual"] = (
        prediction_summary["quantidade"] / len(submission) * 100
    ).round(2)
    probability_summary = summarize_probabilities(test_proba)
    in_sample_metrics = train_in_sample_metrics(y, train_proba, train_pred)

    joblib.dump(final_model, MODEL_PATH)
    cv_metrics.to_csv(CV_METRICS_PATH, index=False)
    cv_summary.to_csv(CV_SUMMARY_PATH, index=False)
    cv_predictions.to_csv(ARTIFACTS_DIR / "predicoes_oof.csv", index=False)
    comparison.to_csv(ARTIFACTS_DIR / "comparacao_lightgbm_2_0.csv", index=False)
    submission.to_csv(SUBMISSION_PATH, index=False)
    probabilities.to_csv(PROBABILITIES_PATH, index=False)
    pd.DataFrame(
        {
            "row_index": np.arange(len(y)),
            "y_true": y,
            "y_pred": train_pred,
            "prob_inadimplente": train_proba,
        }
    ).to_csv(TRAIN_PREDICTIONS_PATH, index=False)

    metadata = {
        "fase": 5,
        "modelo": "XGBClassifier",
        "base": "fase2_0_original",
        "performance_first": True,
        "ethical_final_model": False,
        "test_path": str(test_path.relative_to(ROOT)),
        "submission_path": str(SUBMISSION_PATH.relative_to(ROOT)),
        "threshold": THRESHOLD,
        "n_estimators": n_estimators,
        "best_iterations_cv": best_iterations,
        "n_features": len(features),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "prediction_distribution": prediction_summary.to_dict(orient="records"),
        "probability_summary": probability_summary.to_dict(orient="records"),
        "cv_metrics": cv_summary.to_dict(orient="records"),
        "in_sample_metrics": in_sample_metrics.to_dict(orient="records"),
        "xgboost_version": xgb.__version__,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    write_report(
        test_path=test_path,
        n_estimators=n_estimators,
        X_train_shape=X_train.shape,
        X_test_shape=X_test.shape,
        cv_metrics=cv_metrics,
        cv_summary=cv_summary,
        comparison=comparison,
        submission=submission,
        prediction_summary=prediction_summary,
        probability_summary=probability_summary,
        in_sample_metrics=in_sample_metrics,
    )

    accuracy = cv_summary.loc[cv_summary["metrica"] == "accuracy"].iloc[0]
    print("Fase 5 - submissao XGBoost Fase 2.0 concluida.")
    print(f"CV accuracy: {accuracy['media']} +/- {accuracy['desvio_padrao']}")
    print(f"Submissao: {SUBMISSION_PATH.relative_to(ROOT)}")
    print(f"Modelo final: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
