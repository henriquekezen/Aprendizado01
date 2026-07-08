from __future__ import annotations

from pathlib import Path
import json
import textwrap

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_F2 = ROOT / "artifacts" / "fase2"
ARTIFACTS_F4 = ROOT / "artifacts" / "fase4" / "lightgbm_fase2_original"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase5" / "lightgbm_fase2_0_original"
SUBMISSIONS_DIR = ROOT / "submissions"
DOCS_DIR = ROOT / "docs"

TRAIN_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
EXAMPLE_SUBMISSION_PATH = DATA_DIR / "exemplo_arquivo_respostas.csv"
REPORT_PATH = DOCS_DIR / "FASE5_SUBMISSAO_LIGHTGBM_FASE2_0.md"

PREPROCESSOR_PATH = ARTIFACTS_F2 / "preprocessador.joblib"
FEATURES_PATH = ARTIFACTS_F2 / "features_processadas.csv"
F4_METADATA_PATH = ARTIFACTS_F4 / "metadata.json"
F4_METRICS_PATH = ARTIFACTS_F4 / "metricas_resumo.csv"

MODEL_PATH = ARTIFACTS_DIR / "modelo_final_lightgbm_fase2_0.joblib"
PROBABILITIES_PATH = ARTIFACTS_DIR / "probabilidades_teste.csv"
TRAIN_PREDICTIONS_PATH = ARTIFACTS_DIR / "predicoes_treino_in_sample.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
SUBMISSION_PATH = SUBMISSIONS_DIR / "submissao_lightgbm_fase2_0_original.csv"

TARGET = "inadimplente"
ID_COL = "id_solicitante"
RANDOM_STATE = 42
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


def load_inputs() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, Path]:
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

    y = train[TARGET].astype(int)
    X_train_raw = train.drop(columns=[TARGET])
    return X_train_raw, y, test, example, test_path


def infer_final_n_estimators() -> int:
    metadata = json.loads(F4_METADATA_PATH.read_text(encoding="utf-8"))
    best_iterations = metadata.get("best_iterations", [])
    if not best_iterations:
        return 171
    return int(round(float(np.mean(best_iterations))))


def build_model(n_estimators: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=n_estimators,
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


def write_report(
    test_path: Path,
    n_estimators: int,
    X_train_shape: tuple[int, int],
    X_test_shape: tuple[int, int],
    submission: pd.DataFrame,
    probability_summary: pd.DataFrame,
    prediction_summary: pd.DataFrame,
    in_sample_metrics: pd.DataFrame,
    cv_metrics: pd.DataFrame,
) -> None:
    content = f"""# Fase 5 - Submissao LightGBM Fase 2.0 Original

## Objetivo

Gerar uma submissao usando a trilha bruta/original da Fase 2.0, para comparar contra as submissoes da Fase 2.1 e Fase 2.2.

## Entrada

- Treino: `data/conjunto_de_treinamento.csv`
- Teste: `{test_path.relative_to(ROOT).as_posix()}`
- Preprocessador: `artifacts/fase2/preprocessador.joblib`
- Features: `artifacts/fase2/features_processadas.csv`

## Modelo Final

- Modelo: `LGBMClassifier`
- Base: Fase 2.0 original
- Features usadas: `{X_train_shape[1]}`
- Linhas de treino: `{X_train_shape[0]}`
- Linhas de teste: `{X_test_shape[0]}`
- `n_estimators`: `{n_estimators}`
- Threshold de classificacao: `{THRESHOLD}`

## Referencia de Validacao Cruzada

{markdown_table(cv_metrics)}

## Saidas

- Submissao: `submissions/submissao_lightgbm_fase2_0_original.csv`
- Modelo final: `artifacts/fase5/lightgbm_fase2_0_original/modelo_final_lightgbm_fase2_0.joblib`
- Probabilidades: `artifacts/fase5/lightgbm_fase2_0_original/probabilidades_teste.csv`
- Metadata: `artifacts/fase5/lightgbm_fase2_0_original/metadata.json`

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

    X_train_raw, y, test, example, test_path = load_inputs()
    feature_names = pd.read_csv(FEATURES_PATH)["feature"].tolist()
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    X_train = preprocessor.transform(X_train_raw).tocsr()
    X_test = preprocessor.transform(test).tocsr()

    if X_train.shape[1] != len(feature_names):
        raise ValueError("Matriz de treino desalinhada com features_processadas.csv.")
    if X_test.shape[1] != len(feature_names):
        raise ValueError("Matriz de teste desalinhada com features_processadas.csv.")

    n_estimators = infer_final_n_estimators()
    model = build_model(n_estimators=n_estimators)
    model.fit(X_train, y)

    test_proba = model.predict_proba(X_test, validate_features=False)[:, 1]
    test_pred = (test_proba >= THRESHOLD).astype(int)
    train_proba = model.predict_proba(X_train, validate_features=False)[:, 1]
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
    cv_metrics = pd.read_csv(F4_METRICS_PATH)

    joblib.dump(model, MODEL_PATH)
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
        "modelo": "LGBMClassifier",
        "base": "fase2_0_original",
        "performance_first": True,
        "ethical_final_model": False,
        "test_path": str(test_path.relative_to(ROOT)),
        "submission_path": str(SUBMISSION_PATH.relative_to(ROOT)),
        "threshold": THRESHOLD,
        "n_estimators": n_estimators,
        "n_features": len(feature_names),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "prediction_distribution": prediction_summary.to_dict(orient="records"),
        "probability_summary": probability_summary.to_dict(orient="records"),
        "in_sample_metrics": in_sample_metrics.to_dict(orient="records"),
        "cv_metrics_reference": cv_metrics.to_dict(orient="records"),
        "lightgbm_version": lgb.__version__,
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
        submission=submission,
        probability_summary=probability_summary,
        prediction_summary=prediction_summary,
        in_sample_metrics=in_sample_metrics,
        cv_metrics=cv_metrics,
    )

    print("Fase 5 - submissao LightGBM Fase 2.0 concluida.")
    print(f"Submissao: {SUBMISSION_PATH.relative_to(ROOT)}")
    print(f"Modelo final: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
