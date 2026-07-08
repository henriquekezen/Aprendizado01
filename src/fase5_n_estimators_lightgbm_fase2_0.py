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
ARTIFACTS_DIR = ROOT / "artifacts" / "fase5" / "n_estimators_lightgbm_fase2_0"
SUBMISSIONS_DIR = ROOT / "submissions"
DOCS_DIR = ROOT / "docs"

TRAIN_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
EXAMPLE_SUBMISSION_PATH = DATA_DIR / "exemplo_arquivo_respostas.csv"
REPORT_PATH = DOCS_DIR / "FASE5_N_ESTIMATORS_LIGHTGBM_FASE2_0.md"

PREPROCESSOR_PATH = ARTIFACTS_F2 / "preprocessador.joblib"
FEATURES_PATH = ARTIFACTS_F2 / "features_processadas.csv"
BASELINE_PROBABILITIES_PATH = ROOT / "artifacts" / "fase5" / "lightgbm_fase2_0_original" / "probabilidades_teste.csv"
BASELINE_SUBMISSION_PATH = SUBMISSIONS_DIR / "submissao_lightgbm_fase2_0_original.csv"

SUMMARY_PATH = ARTIFACTS_DIR / "resumo_n_estimators.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

TARGET = "inadimplente"
ID_COL = "id_solicitante"
RANDOM_STATE = 42
THRESHOLD = 0.5

N_ESTIMATORS_CANDIDATES = [130, 150, 160, 185, 210, 250]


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


def load_inputs() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, Path, list[str]]:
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
    features = pd.read_csv(FEATURES_PATH)["feature"].tolist()
    return X_train_raw, y, test, example, test_path, features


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


def summarize_probabilities(probabilities: np.ndarray) -> dict[str, float]:
    return {
        "prob_min": round(float(np.min(probabilities)), 6),
        "prob_p25": round(float(np.quantile(probabilities, 0.25)), 6),
        "prob_media": round(float(np.mean(probabilities)), 6),
        "prob_mediana": round(float(np.median(probabilities)), 6),
        "prob_p75": round(float(np.quantile(probabilities, 0.75)), 6),
        "prob_max": round(float(np.max(probabilities)), 6),
    }


def train_in_sample_metrics(y: pd.Series, probabilities: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "train_accuracy": round(float(accuracy_score(y, predictions)), 6),
        "train_precision": round(float(precision_score(y, predictions, zero_division=0)), 6),
        "train_recall": round(float(recall_score(y, predictions, zero_division=0)), 6),
        "train_f1": round(float(f1_score(y, predictions, zero_division=0)), 6),
        "train_roc_auc": round(float(roc_auc_score(y, probabilities)), 6),
    }


def write_report(summary: pd.DataFrame, test_path: Path, n_features: int) -> None:
    content = f"""# Fase 5 - Variacoes de n_estimators LightGBM Fase 2.0

## Objetivo

Gerar exatamente 6 submissoes alternativas do modelo unico LightGBM Fase 2.0, variando apenas `n_estimators`, porque o usuario informou limite de 6 submits restantes no dia.

## Base

- Modelo campeao atual: LightGBM Fase 2.0 original
- Score conhecido do campeao: `60.64%`
- `n_estimators` do campeao: `171`
- Threshold: `{THRESHOLD}`
- Teste: `{test_path.relative_to(ROOT).as_posix()}`
- Features: `{n_features}`

## Submissoes Geradas

{markdown_table(summary)}

## Ordem Recomendada de Submit

1. `submissions/submissao_lightgbm_fase2_0_nest_185.csv`
2. `submissions/submissao_lightgbm_fase2_0_nest_160.csv`
3. `submissions/submissao_lightgbm_fase2_0_nest_150.csv`
4. `submissions/submissao_lightgbm_fase2_0_nest_210.csv`
5. `submissions/submissao_lightgbm_fase2_0_nest_130.csv`
6. `submissions/submissao_lightgbm_fase2_0_nest_250.csv`

## Leitura

Os valores próximos de `171` são os mais importantes. Se `185` ou `160` superar `60.64%`, fazemos uma segunda rodada mais fina ao redor do melhor valor.
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    X_train_raw, y, test, example, test_path, features = load_inputs()
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    X_train = preprocessor.transform(X_train_raw).tocsr()
    X_test = preprocessor.transform(test).tocsr()

    if X_train.shape[1] != len(features):
        raise ValueError("Matriz de treino desalinhada com features_processadas.csv.")
    if X_test.shape[1] != len(features):
        raise ValueError("Matriz de teste desalinhada com features_processadas.csv.")

    baseline_submission = pd.read_csv(BASELINE_SUBMISSION_PATH)
    baseline_probabilities = pd.read_csv(BASELINE_PROBABILITIES_PATH)
    rows = []

    for n_estimators in N_ESTIMATORS_CANDIDATES:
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

        submission_path = SUBMISSIONS_DIR / f"submissao_lightgbm_fase2_0_nest_{n_estimators}.csv"
        probability_path = ARTIFACTS_DIR / f"probabilidades_nest_{n_estimators}.csv"
        model_path = ARTIFACTS_DIR / f"modelo_nest_{n_estimators}.joblib"

        submission.to_csv(submission_path, index=False)
        probabilities.to_csv(probability_path, index=False)
        joblib.dump(model, model_path)

        counts = submission[TARGET].value_counts().to_dict()
        zeros = int(counts.get(0, 0))
        ones = int(counts.get(1, 0))
        row = {
            "n_estimators": n_estimators,
            "arquivo": submission_path.relative_to(ROOT).as_posix(),
            "classe_0": zeros,
            "classe_1": ones,
            "classe_0_pct": round(zeros / len(submission) * 100, 2),
            "classe_1_pct": round(ones / len(submission) * 100, 2),
            "mudancas_vs_171": int((submission[TARGET] != baseline_submission[TARGET]).sum()),
            "prob_media_abs_diff_vs_171": round(
                float(np.mean(np.abs(test_proba - baseline_probabilities["prob_inadimplente"].to_numpy()))),
                6,
            ),
            **summarize_probabilities(test_proba),
            **train_in_sample_metrics(y, train_proba, train_pred),
        }
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_PATH, index=False)

    metadata = {
        "modelo_base": "lightgbm_fase2_0_original",
        "baseline_n_estimators": 171,
        "threshold": THRESHOLD,
        "n_estimators_candidates": N_ESTIMATORS_CANDIDATES,
        "n_features": len(features),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "summary": summary.to_dict(orient="records"),
        "lightgbm_version": lgb.__version__,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(summary, test_path, len(features))

    print("Submissoes por n_estimators geradas.")
    print(f"Resumo: {SUMMARY_PATH.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
