from __future__ import annotations

from pathlib import Path
import json
import warnings

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_F2 = ROOT / "artifacts" / "fase2"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase5" / "cv_n_estimators_lightgbm_fase2_0"

TRAIN_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
PREPROCESSOR_PATH = ARTIFACTS_F2 / "preprocessador.joblib"
PHASE2_METADATA_PATH = ARTIFACTS_F2 / "metadata.json"
FOLD_RESULTS_PATH = ARTIFACTS_DIR / "resultados_por_fold.csv"
SUMMARY_PATH = ARTIFACTS_DIR / "resumo_cv_n_estimators.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

TARGET = "inadimplente"
RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD = 0.5
N_ESTIMATORS_CANDIDATES = [130, 150, 160, 171, 185, 210, 250, 259, 260, 265, 300]


def load_inputs() -> tuple[pd.DataFrame, pd.Series, Pipeline, list[str]]:
    train = pd.read_csv(TRAIN_PATH)
    y = train[TARGET].astype(int)
    X = train.drop(columns=[TARGET])

    phase2_metadata = json.loads(PHASE2_METADATA_PATH.read_text(encoding="utf-8"))
    dropped_columns = [
        column for column in phase2_metadata["dropped_columns"] if column in X.columns
    ]
    X = X.drop(columns=dropped_columns)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    if X.shape[0] != len(y):
        raise ValueError(f"X e y desalinhados: {X.shape[0]} linhas vs {len(y)} alvos")
    return X, y, preprocessor, dropped_columns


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


def run_cross_validation(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor_template: Pipeline,
) -> pd.DataFrame:
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    rows = []

    for fold, (train_idx, validation_idx) in enumerate(splitter.split(X, y), start=1):
        preprocessor = clone(preprocessor_template)
        X_train = preprocessor.fit_transform(
            X.iloc[train_idx], y.iloc[train_idx]
        ).tocsr()
        X_validation = preprocessor.transform(X.iloc[validation_idx]).tocsr()

        for n_estimators in N_ESTIMATORS_CANDIDATES:
            model = build_model(n_estimators)
            model.fit(X_train, y.iloc[train_idx])
            probabilities = model.predict_proba(
                X_validation, validate_features=False
            )[:, 1]
            predictions = (probabilities >= THRESHOLD).astype(int)
            rows.append(
                {
                    "n_estimators": n_estimators,
                    "fold": fold,
                    "train_size": len(train_idx),
                    "validation_size": len(validation_idx),
                    "n_features": X_train.shape[1],
                    "accuracy": round(
                        float(accuracy_score(y.iloc[validation_idx], predictions)), 6
                    ),
                }
            )
            print(
                f"n_estimators={n_estimators:>3} | fold={fold} | "
                f"accuracy={rows[-1]['accuracy']:.4f}"
            )

    return pd.DataFrame(rows).sort_values(["n_estimators", "fold"]).reset_index(drop=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results.groupby("n_estimators", sort=False)["accuracy"]
        .agg(
            cv_accuracy_mean="mean",
            cv_accuracy_std="std",
            cv_accuracy_min="min",
            cv_accuracy_max="max",
        )
        .reset_index()
    )
    numeric_columns = summary.columns.difference(["n_estimators"])
    summary[numeric_columns] = summary[numeric_columns].round(6)
    return summary


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names.*",
        category=UserWarning,
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X, y, preprocessor_template, dropped_columns = load_inputs()
    results = run_cross_validation(X, y, preprocessor_template)
    summary = summarize(results)

    results.to_csv(FOLD_RESULTS_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)

    metadata = {
        "modelo": "LGBMClassifier",
        "base": "fase2_original",
        "metric": "accuracy",
        "threshold": THRESHOLD,
        "n_splits": N_SPLITS,
        "splitter": "StratifiedKFold(shuffle=True)",
        "random_state": RANDOM_STATE,
        "preprocessing_fit_within_each_fold": True,
        "dropped_columns": dropped_columns,
        "n_estimators_candidates": N_ESTIMATORS_CANDIDATES,
        "raw_model_input_shape": list(X.shape),
        "processed_feature_counts_by_fold": (
            results[["fold", "n_features"]]
            .drop_duplicates()
            .set_index("fold")["n_features"]
            .to_dict()
        ),
        "model_parameters_fixed": {
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 40,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        },
        "lightgbm_version": lgb.__version__,
        "results": summary.to_dict(orient="records"),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nResumo da validacao cruzada:")
    print(summary.to_string(index=False))
    print(f"\nResultados por fold: {FOLD_RESULTS_PATH.relative_to(ROOT)}")
    print(f"Resumo: {SUMMARY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
