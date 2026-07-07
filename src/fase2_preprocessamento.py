from __future__ import annotations

from pathlib import Path
import json
import textwrap

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from fase2_transformers import FeatureEngineer, FeatureEngineeringConfig, to_string_array


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase2"

TREINO_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
RELATORIO_PATH = DOCS_DIR / "FASE2_PREPROCESSAMENTO.md"
PIPELINE_PATH = ARTIFACTS_DIR / "preprocessador.joblib"
X_PATH = ARTIFACTS_DIR / "X_treino_processado.npz"
Y_PATH = ARTIFACTS_DIR / "y_treino.csv"
FEATURES_PATH = ARTIFACTS_DIR / "features_processadas.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

TARGET = "inadimplente"
ID_COL = "id_solicitante"
RANDOM_STATE = 42

COLUMNS_TO_DROP = [
    ID_COL,
    "grau_instrucao",
    "possui_telefone_celular",
]

BASE_NUMERIC_COLUMNS = [
    "idade",
    "qtde_dependentes",
    "meses_na_residencia",
    "renda_mensal_regular",
    "renda_extra",
    "qtde_contas_bancarias",
    "qtde_contas_bancarias_especiais",
    "valor_patrimonio_pessoal",
    "meses_no_trabalho",
]

CATEGORICAL_COLUMNS = [
    "produto_solicitado",
    "dia_vencimento",
    "forma_envio_solicitacao",
    "tipo_endereco",
    "sexo",
    "estado_civil",
    "nacionalidade",
    "estado_onde_nasceu",
    "estado_onde_reside",
    "possui_telefone_residencial",
    "codigo_area_telefone_residencial",
    "tipo_residencia",
    "possui_email",
    "possui_cartao_visa",
    "possui_cartao_mastercard",
    "possui_cartao_diners",
    "possui_cartao_amex",
    "possui_outros_cartoes",
    "possui_carro",
    "vinculo_formal_com_empresa",
    "estado_onde_trabalha",
    "possui_telefone_trabalho",
    "codigo_area_telefone_trabalho",
    "profissao",
    "ocupacao",
    "profissao_companheiro",
    "grau_instrucao_companheiro",
    "local_onde_reside",
    "local_onde_trabalha",
]

LOG_COLUMNS = [
    "renda_mensal_regular",
    "renda_extra",
    "valor_patrimonio_pessoal",
    "qtde_dependentes",
    "meses_na_residencia",
    "meses_no_trabalho",
]

OUTLIER_COLUMNS = [
    "idade",
    "qtde_dependentes",
    "meses_na_residencia",
    "renda_mensal_regular",
    "renda_extra",
    "valor_patrimonio_pessoal",
    "meses_no_trabalho",
]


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


def read_train() -> pd.DataFrame:
    return pd.read_csv(TREINO_PATH, sep=",")


def split_features_target(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = train[TARGET].copy()
    X = train.drop(columns=[TARGET])
    return X, y


def existing(columns: list[str], frame: pd.DataFrame) -> list[str]:
    return [column for column in columns if column in frame.columns]


def build_preprocessor(X: pd.DataFrame) -> Pipeline:
    base_numeric = existing(BASE_NUMERIC_COLUMNS, X)
    categorical = existing(CATEGORICAL_COLUMNS, X)
    log_features = [f"{column}_log1p" for column in existing(LOG_COLUMNS, X)]
    outlier_flags = [f"{column}_acima_p99" for column in existing(OUTLIER_COLUMNS, X)]

    numeric_features = base_numeric + log_features

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "to_string",
                FunctionTransformer(
                    to_string_array,
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    flag_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical),
            ("flags", flag_pipeline, outlier_flags),
        ],
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                FeatureEngineer(
                    FeatureEngineeringConfig(
                        log_columns=tuple(existing(LOG_COLUMNS, X)),
                        outlier_columns=tuple(existing(OUTLIER_COLUMNS, X)),
                        outlier_quantile=0.99,
                    )
                ),
            ),
            ("column_transformer", column_transformer),
        ]
    )


def feature_names(preprocessor: Pipeline) -> list[str]:
    transformer = preprocessor.named_steps["column_transformer"]
    return transformer.get_feature_names_out().tolist()


def summarize_missing(train: pd.DataFrame) -> pd.DataFrame:
    missing = train.isna().sum()
    summary = (
        pd.DataFrame(
            {
                "variavel": missing.index,
                "faltantes": missing.values,
                "faltantes_pct": (missing.values / len(train) * 100).round(2),
            }
        )
        .query("faltantes > 0")
        .sort_values("faltantes", ascending=False)
    )
    return summary


def summarize_outliers(
    train: pd.DataFrame, preprocessor: Pipeline
) -> tuple[pd.DataFrame, dict[str, float]]:
    engineer = preprocessor.named_steps["feature_engineering"]
    thresholds = engineer.outlier_thresholds_
    rows = []

    for column, threshold in thresholds.items():
        numeric = pd.to_numeric(train[column], errors="coerce")
        rows.append(
            {
                "variavel": column,
                "p99": round(threshold, 4),
                "acima_p99": int((numeric > threshold).sum()),
                "max": round(float(numeric.max()), 4),
            }
        )

    return pd.DataFrame(rows), thresholds


def validate_processed_matrix(X_processed, y: pd.Series, features: list[str]) -> dict[str, object]:
    if sparse.issparse(X_processed):
        has_nan = bool(np.isnan(X_processed.data).any())
        matrix_format = X_processed.getformat()
        density = float(X_processed.nnz / (X_processed.shape[0] * X_processed.shape[1]))
    else:
        has_nan = bool(np.isnan(X_processed).any())
        matrix_format = "dense"
        density = float(np.count_nonzero(X_processed) / X_processed.size)

    return {
        "linhas": int(X_processed.shape[0]),
        "colunas": int(X_processed.shape[1]),
        "alvo_linhas": int(len(y)),
        "sem_nan": not has_nan,
        "formato_matriz": matrix_format,
        "densidade": round(density, 6),
        "features_nomeadas": len(features),
        "features_unicas": len(set(features)) == len(features),
    }


def write_artifacts(
    preprocessor: Pipeline,
    X_processed,
    y: pd.Series,
    features: list[str],
    metadata: dict[str, object],
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, PIPELINE_PATH)
    sparse.save_npz(X_PATH, X_processed.tocsr() if sparse.issparse(X_processed) else sparse.csr_matrix(X_processed))
    y.to_csv(Y_PATH, index=False)
    pd.DataFrame({"feature": features}).to_csv(FEATURES_PATH, index=False)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def write_report(
    train: pd.DataFrame,
    y: pd.Series,
    features: list[str],
    missing_summary: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    validation: dict[str, object],
    metadata: dict[str, object],
) -> None:
    target_summary = (
        y.value_counts()
        .sort_index()
        .rename_axis(TARGET)
        .reset_index(name="quantidade")
    )
    target_summary["percentual"] = (target_summary["quantidade"] / len(y) * 100).round(2)

    columns_removed = pd.DataFrame({"coluna": COLUMNS_TO_DROP})
    feature_type_summary = pd.DataFrame(
        {
            "grupo": [
                "numericas_base",
                "categoricas_one_hot",
                "features_log1p",
                "flags_acima_p99",
                "features_processadas_finais",
            ],
            "quantidade": [
                len(metadata["numeric_base_columns"]),
                len(metadata["categorical_columns"]),
                len(metadata["log_columns"]),
                len(metadata["outlier_columns"]),
                len(features),
            ],
        }
    )

    content = f"""# Fase 2 - Pre-processamento dos Dados

## Objetivo

Transformar a base bruta em uma matriz numerica pronta para modelagem, sem tocar no conjunto de teste da competicao e evitando vazamento de dados. A fonte da verdade desta fase e um `Pipeline` do scikit-learn salvo em disco.

## Decisoes Arquiteturais

| Decisao | Escolha | Pros | Contras |
| --- | --- | --- | --- |
| Fonte da verdade | `Pipeline` + `ColumnTransformer` | Reprodutivel, reduz vazamento, reaplicavel na Fase 5 | Menos inspecionavel que um CSV manual |
| Codificacao categorica | One-hot com `handle_unknown=\"ignore\"` | Evita ordem falsa e aceita categorias novas | Aumenta dimensionalidade |
| Faltantes numericos | Mediana | Robusta contra outliers | Nao modela relacao entre variaveis |
| Faltantes categoricos | Categoria `MISSING` | Preserva sinal de ausencia | Pode criar categorias pouco informativas |
| Escala numerica | `RobustScaler` | Mais estavel com extremos | Mantem extremos, apenas reescala |
| Outliers | Flags acima do p99 + `log1p` | Preserva informacao e reduz assimetria | Cria mais features |
| Persistencia da matriz | `.npz` esparso | Adequado para one-hot de alta cardinalidade | Menos legivel que CSV |

## Entradas e Saidas

Entrada:

- `data/conjunto_de_treinamento.csv`

Saidas:

- `artifacts/fase2/preprocessador.joblib`
- `artifacts/fase2/X_treino_processado.npz`
- `artifacts/fase2/y_treino.csv`
- `artifacts/fase2/features_processadas.csv`
- `artifacts/fase2/metadata.json`

## Colunas Removidas dos Atributos

{markdown_table(columns_removed)}

`id_solicitante` e identificador. `grau_instrucao` e `possui_telefone_celular` foram removidas por serem constantes no treinamento, conforme a Fase 1.

## Valores Faltantes Tratados

{markdown_table(missing_summary)}

Numericas foram imputadas com mediana. Categoricas foram imputadas com `MISSING`.

## Outliers Sinalizados

{markdown_table(outlier_summary)}

As flags indicam valores acima do p99 aprendido no `fit`. Nenhuma linha foi removida.

## Distribuicao do Alvo

{markdown_table(target_summary)}

O alvo foi salvo separadamente e nao entrou nas features.

## Resumo das Features

{markdown_table(feature_type_summary)}

## Validacoes

| Validacao | Resultado |
| --- | --- |
| Linhas processadas | `{validation["linhas"]}` |
| Colunas processadas | `{validation["colunas"]}` |
| Linhas do alvo | `{validation["alvo_linhas"]}` |
| Matriz sem NaN | `{validation["sem_nan"]}` |
| Formato da matriz | `{validation["formato_matriz"]}` |
| Densidade da matriz | `{validation["densidade"]}` |
| Features nomeadas | `{validation["features_nomeadas"]}` |
| Nomes de features unicos | `{validation["features_unicas"]}` |

## Encaminhamento

A Fase 3 deve usar o pipeline e a matriz processada para analise de atributos. A Fase 4 deve encaixar este pre-processamento dentro da validacao cruzada, treinando o pipeline apenas nos folds de treino para evitar vazamento.
"""

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    RELATORIO_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    train = read_train()
    X, y = split_features_target(train)

    X_model = X.drop(columns=[column for column in COLUMNS_TO_DROP if column in X.columns])

    preprocessor = build_preprocessor(X_model)
    X_processed = preprocessor.fit_transform(X_model, y)
    features = feature_names(preprocessor)

    missing_summary = summarize_missing(train)
    outlier_summary, thresholds = summarize_outliers(train, preprocessor)
    validation = validate_processed_matrix(X_processed, y, features)

    metadata = {
        "random_state": RANDOM_STATE,
        "target": TARGET,
        "id_column": ID_COL,
        "input_rows": int(train.shape[0]),
        "input_columns": int(train.shape[1]),
        "dropped_columns": COLUMNS_TO_DROP,
        "numeric_base_columns": existing(BASE_NUMERIC_COLUMNS, X_model),
        "categorical_columns": existing(CATEGORICAL_COLUMNS, X_model),
        "log_columns": existing(LOG_COLUMNS, X_model),
        "outlier_columns": existing(OUTLIER_COLUMNS, X_model),
        "outlier_thresholds_p99": thresholds,
        "validation": validation,
    }

    write_artifacts(preprocessor, X_processed, y, features, metadata)
    write_report(train, y, features, missing_summary, outlier_summary, validation, metadata)

    print("Fase 2 concluida.")
    print(f"Pipeline: {PIPELINE_PATH.relative_to(ROOT)}")
    print(f"Matriz processada: {X_PATH.relative_to(ROOT)}")
    print(f"Relatorio: {RELATORIO_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
