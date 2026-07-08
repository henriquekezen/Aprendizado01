from __future__ import annotations

from pathlib import Path
import json
import textwrap
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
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
DATA_DIR = ROOT / "data"
ARTIFACTS_F2 = ROOT / "artifacts" / "fase2"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase5" / "ensemble_folds_lightgbm_fase2_0"
SUBMISSIONS_DIR = ROOT / "submissions"
DOCS_DIR = ROOT / "docs"

TRAIN_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
EXAMPLE_SUBMISSION_PATH = DATA_DIR / "exemplo_arquivo_respostas.csv"
REPORT_PATH = DOCS_DIR / "FASE5_ENSEMBLE_FOLDS_LIGHTGBM_FASE2_0.md"

PREPROCESSOR_PATH = ARTIFACTS_F2 / "preprocessador.joblib"
X_TRAIN_PATH = ARTIFACTS_F2 / "X_treino_processado.npz"
Y_TRAIN_PATH = ARTIFACTS_F2 / "y_treino.csv"
FEATURES_PATH = ARTIFACTS_F2 / "features_processadas.csv"

OOF_PREDICTIONS_PATH = ARTIFACTS_DIR / "predicoes_oof.csv"
TEST_PROBABILITIES_PATH = ARTIFACTS_DIR / "probabilidades_teste_ensemble.csv"
FOLD_TEST_PROBABILITIES_PATH = ARTIFACTS_DIR / "probabilidades_teste_por_fold.csv"
METRICS_CV_PATH = ARTIFACTS_DIR / "metricas_cv.csv"
METRICS_SUMMARY_PATH = ARTIFACTS_DIR / "metricas_resumo.csv"
SUBMISSIONS_SUMMARY_PATH = ARTIFACTS_DIR / "resumo_submissoes.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

TARGET = "inadimplente"
ID_COL = "id_solicitante"
RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLDS = [0.49, 0.50]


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


def transform_test(test: pd.DataFrame) -> sparse.csr_matrix:
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return preprocessor.transform(test).tocsr()


def build_model(seed: int = RANDOM_STATE) -> lgb.LGBMClassifier:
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
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def metrics_for_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, predictions)), 6),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_fold_ensemble(
    X_train: sparse.csr_matrix,
    y: pd.Series,
    X_test: sparse.csr_matrix,
    example: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[int]]:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_proba = np.zeros(len(y), dtype=float)
    test_fold_probas = []
    metrics_rows = []
    best_iterations = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X_train, y), start=1):
        model = build_model()
        model.fit(
            X_train[train_idx],
            y.iloc[train_idx],
            eval_set=[(X_train[valid_idx], y.iloc[valid_idx])],
            eval_metric="binary_logloss",
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        valid_proba = model.predict_proba(X_train[valid_idx], validate_features=False)[:, 1]
        test_proba = model.predict_proba(X_test, validate_features=False)[:, 1]
        oof_proba[valid_idx] = valid_proba
        test_fold_probas.append(test_proba)
        best_iteration = int(model.best_iteration_ or model.n_estimators)
        best_iterations.append(best_iteration)

        fold_metrics = metrics_for_threshold(y.iloc[valid_idx], valid_proba, threshold=0.50)
        fold_metrics.update(
            {
                "fold": fold,
                "train_size": int(len(train_idx)),
                "valid_size": int(len(valid_idx)),
                "best_iteration": best_iteration,
            }
        )
        metrics_rows.append(fold_metrics)

    test_fold_matrix = np.column_stack(test_fold_probas)
    test_mean_proba = test_fold_matrix.mean(axis=1)

    oof_predictions = pd.DataFrame(
        {
            "row_index": np.arange(len(y)),
            "y_true": y.to_numpy(),
            "prob_inadimplente": oof_proba,
            "pred_thr_050": (oof_proba >= 0.50).astype(int),
            "pred_thr_049": (oof_proba >= 0.49).astype(int),
        }
    )
    test_probabilities = pd.DataFrame(
        {
            ID_COL: example[ID_COL],
            "prob_inadimplente": test_mean_proba,
        }
    )
    fold_probabilities = pd.DataFrame({ID_COL: example[ID_COL]})
    for fold_idx in range(test_fold_matrix.shape[1]):
        fold_probabilities[f"prob_fold_{fold_idx + 1}"] = test_fold_matrix[:, fold_idx]
    fold_probabilities["prob_media"] = test_mean_proba

    return pd.DataFrame(metrics_rows), oof_predictions, test_probabilities, fold_probabilities, best_iterations


def summarize_oof(oof_predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y_true = oof_predictions["y_true"]
    probabilities = oof_predictions["prob_inadimplente"].to_numpy()
    for threshold in THRESHOLDS:
        row = metrics_for_threshold(y_true, probabilities, threshold)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_probabilities(probabilities: pd.Series) -> pd.DataFrame:
    values = probabilities.to_numpy()
    return pd.DataFrame(
        {
            "estatistica": ["min", "p25", "media", "mediana", "p75", "max"],
            "valor": [
                round(float(np.min(values)), 6),
                round(float(np.quantile(values, 0.25)), 6),
                round(float(np.mean(values)), 6),
                round(float(np.median(values)), 6),
                round(float(np.quantile(values, 0.75)), 6),
                round(float(np.max(values)), 6),
            ],
        }
    )


def threshold_slug(threshold: float) -> str:
    return f"{int(round(threshold * 100)):03d}"


def write_submissions(
    test_probabilities: pd.DataFrame,
    example: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    baseline_path = SUBMISSIONS_DIR / "submissao_lightgbm_fase2_0_original.csv"
    baseline = pd.read_csv(baseline_path) if baseline_path.exists() else None

    for threshold in THRESHOLDS:
        predictions = (test_probabilities["prob_inadimplente"] >= threshold).astype(int)
        submission = pd.DataFrame(
            {
                ID_COL: example[ID_COL],
                TARGET: predictions,
            }
        )
        output_path = (
            SUBMISSIONS_DIR
            / f"submissao_lightgbm_fase2_0_ensemble_folds_thr_{threshold_slug(threshold)}.csv"
        )
        submission.to_csv(output_path, index=False)

        counts = predictions.value_counts().to_dict()
        zeros = int(counts.get(0, 0))
        ones = int(counts.get(1, 0))
        changes_vs_single = None
        if baseline is not None:
            changes_vs_single = int((submission[TARGET] != baseline[TARGET]).sum())
        rows.append(
            {
                "threshold": threshold,
                "arquivo": output_path.relative_to(ROOT).as_posix(),
                "classe_0": zeros,
                "classe_1": ones,
                "classe_0_pct": round(zeros / len(submission) * 100, 2),
                "classe_1_pct": round(ones / len(submission) * 100, 2),
                "mudancas_vs_modelo_unico_050": changes_vs_single,
            }
        )

    return pd.DataFrame(rows)


def write_report(
    test_path: Path,
    features: list[str],
    metrics_cv: pd.DataFrame,
    metrics_summary: pd.DataFrame,
    submissions_summary: pd.DataFrame,
    probability_summary: pd.DataFrame,
    best_iterations: list[int],
) -> None:
    content = f"""# Fase 5 - Ensemble de Folds LightGBM Fase 2.0

## Objetivo

Gerar submissoes usando media de probabilidades de 5 modelos LightGBM treinados nos folds da Fase 2.0 original.

## Metodo

Cada modelo treina em 4/5 dos dados e valida em 1/5. O teste e previsto pelos 5 modelos, e a probabilidade final e a media das 5 probabilidades.

## Entrada

- Treino processado: `artifacts/fase2/X_treino_processado.npz`
- Teste bruto: `{test_path.relative_to(ROOT).as_posix()}`
- Preprocessador: `artifacts/fase2/preprocessador.joblib`
- Features: `{len(features)}`

## Configuracao

- Modelo: `LGBMClassifier`
- `n_estimators=1000` com early stopping de 50 rounds por fold
- `learning_rate=0.05`
- `num_leaves=31`
- `random_state={RANDOM_STATE}`
- Folds: `{N_SPLITS}`
- Melhores iteracoes: `{best_iterations}`
- Media das melhores iteracoes: `{round(float(np.mean(best_iterations)), 2)}`

## Performance OOF

{markdown_table(metrics_summary)}

## Metricas Por Fold no Threshold 0.50

{markdown_table(metrics_cv)}

## Submissoes Geradas

{markdown_table(submissions_summary)}

## Probabilidades Medias no Teste

{markdown_table(probability_summary)}

## Observacao

Esse ensemble nao usa todos os 20.000 dados em cada modelo, mas reduz variancia ao fazer media de 5 modelos. Como o melhor submit atual foi o modelo unico LightGBM 2.0 com threshold 0.50, os arquivos mais importantes para testar primeiro sao os thresholds `0.50` e `0.49`.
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
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y, test, example, test_path, features = load_inputs()
    X_test = transform_test(test)
    if X_test.shape[1] != len(features):
        raise ValueError("Matriz de teste desalinhada com features_processadas.csv.")

    metrics_cv, oof_predictions, test_probabilities, fold_probabilities, best_iterations = run_fold_ensemble(
        X_train,
        y,
        X_test,
        example,
    )
    metrics_summary = summarize_oof(oof_predictions)
    submissions_summary = write_submissions(test_probabilities, example)
    probability_summary = summarize_probabilities(test_probabilities["prob_inadimplente"])

    metrics_cv.to_csv(METRICS_CV_PATH, index=False)
    metrics_summary.to_csv(METRICS_SUMMARY_PATH, index=False)
    oof_predictions.to_csv(OOF_PREDICTIONS_PATH, index=False)
    test_probabilities.to_csv(TEST_PROBABILITIES_PATH, index=False)
    fold_probabilities.to_csv(FOLD_TEST_PROBABILITIES_PATH, index=False)
    submissions_summary.to_csv(SUBMISSIONS_SUMMARY_PATH, index=False)

    metadata = {
        "fase": 5,
        "modelo": "LGBMClassifier",
        "base": "fase2_0_original",
        "estrategia": "ensemble_folds",
        "performance_first": True,
        "ethical_final_model": False,
        "test_path": str(test_path.relative_to(ROOT)),
        "thresholds": THRESHOLDS,
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "n_features": len(features),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "best_iterations": best_iterations,
        "metrics_summary": metrics_summary.to_dict(orient="records"),
        "submissions_summary": submissions_summary.to_dict(orient="records"),
        "probability_summary": probability_summary.to_dict(orient="records"),
        "lightgbm_version": lgb.__version__,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(
        test_path=test_path,
        features=features,
        metrics_cv=metrics_cv,
        metrics_summary=metrics_summary,
        submissions_summary=submissions_summary,
        probability_summary=probability_summary,
        best_iterations=best_iterations,
    )

    best_oof = metrics_summary.sort_values("accuracy", ascending=False).iloc[0]
    print("Fase 5 - ensemble de folds LightGBM Fase 2.0 concluido.")
    print(f"Melhor OOF: threshold={best_oof['threshold']} accuracy={best_oof['accuracy']}")
    print(f"Resumo: {SUBMISSIONS_SUMMARY_PATH.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
