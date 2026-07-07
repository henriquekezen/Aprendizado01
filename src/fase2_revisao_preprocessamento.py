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

from fase2_transformers import (
    EthicalFeatureEngineer,
    FeatureEngineer,
    FeatureEngineeringConfig,
    to_string_array,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase2_revisao"

TREINO_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
RELATORIO_PATH = DOCS_DIR / "FASE2_REVISAO_IMPLEMENTADA.md"
PIPELINE_PATH = ARTIFACTS_DIR / "preprocessador_balanceado.joblib"
X_PATH = ARTIFACTS_DIR / "X_treino_balanceado.npz"
Y_PATH = ARTIFACTS_DIR / "y_treino.csv"
FEATURES_PATH = ARTIFACTS_DIR / "features_balanceadas.csv"
FEATURE_METADATA_PATH = ARTIFACTS_DIR / "feature_metadata.csv"
AUDIT_PATH = ARTIFACTS_DIR / "variaveis_auditoria.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

TARGET = "inadimplente"
ID_COL = "id_solicitante"
RANDOM_STATE = 42

SENSITIVE_AUDIT_ONLY = [
    "sexo",
    "nacionalidade",
    "estado_onde_nasceu",
]

PROXY_AUDIT_ONLY = [
    "idade",
    "estado_onde_reside",
    "estado_onde_trabalha",
    "codigo_area_telefone_residencial",
    "codigo_area_telefone_trabalho",
    "local_onde_reside",
    "local_onde_trabalha",
]

CONSTANT_OR_NON_PREDICTIVE = [
    ID_COL,
    "grau_instrucao",
    "possui_telefone_celular",
]

NUMERIC_COLUMNS = [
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
    "estado_civil",
    "possui_telefone_residencial",
    "tipo_residencia",
    "possui_email",
    "possui_cartao_visa",
    "possui_cartao_mastercard",
    "possui_cartao_diners",
    "possui_cartao_amex",
    "possui_outros_cartoes",
    "possui_carro",
    "vinculo_formal_com_empresa",
    "possui_telefone_trabalho",
    "profissao",
    "ocupacao",
    "profissao_companheiro",
    "grau_instrucao_companheiro",
    "faixa_etaria",
    "regiao_reside",
    "mora_onde_nasceu",
    "trabalha_onde_reside",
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
    "qtde_dependentes",
    "meses_na_residencia",
    "renda_mensal_regular",
    "renda_extra",
    "valor_patrimonio_pessoal",
    "meses_no_trabalho",
]

ASTERISK_VARIABLES = {
    "faixa_etaria",
    "regiao_reside",
    "mora_onde_nasceu",
    "trabalha_onde_reside",
}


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


def existing(columns: list[str], frame: pd.DataFrame) -> list[str]:
    return [column for column in columns if column in frame.columns]


def read_train() -> pd.DataFrame:
    return pd.read_csv(TREINO_PATH, sep=",")


def build_preprocessor(X: pd.DataFrame) -> Pipeline:
    numeric_features = NUMERIC_COLUMNS + [f"{column}_log1p" for column in LOG_COLUMNS]
    outlier_flags = [f"{column}_acima_p99" for column in OUTLIER_COLUMNS]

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
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
            ("flags", flag_pipeline, outlier_flags),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("ethical_features", EthicalFeatureEngineer()),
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


def base_variable_from_feature(feature: str) -> str:
    if feature.startswith("numeric__"):
        name = feature.removeprefix("numeric__")
    elif feature.startswith("flags__"):
        name = feature.removeprefix("flags__")
    elif feature.startswith("categorical__"):
        name = feature.removeprefix("categorical__")
    else:
        name = feature

    for suffix in ["_log1p", "_acima_p99"]:
        if name.endswith(suffix):
            return name.removesuffix(suffix)

    candidates = sorted(CATEGORICAL_COLUMNS, key=len, reverse=True)
    for column in candidates:
        if name == column or name.startswith(f"{column}_"):
            return column

    return name


def technical_type(feature: str, variable: str) -> str:
    if feature.startswith("numeric__") and feature.endswith("_log1p"):
        return "log1p"
    if feature.startswith("numeric__"):
        return "numerica_escalada"
    if feature.startswith("flags__"):
        return "flag_p99"
    if variable == "faixa_etaria":
        return "faixa_etaria_one_hot"
    if variable in {"mora_onde_nasceu", "trabalha_onde_reside"}:
        return "estabilidade_one_hot"
    if variable == "regiao_reside":
        return "geografia_agregada_one_hot"
    return "categorica_one_hot"


def ethical_group(variable: str) -> str:
    if variable == "faixa_etaria":
        return "idade_controlada"
    if variable == "regiao_reside":
        return "geografia_agregada"
    if variable in {"mora_onde_nasceu", "trabalha_onde_reside"}:
        return "estabilidade_mobilidade"
    if variable in {
        "renda_mensal_regular",
        "renda_extra",
        "valor_patrimonio_pessoal",
        "profissao",
        "ocupacao",
        "profissao_companheiro",
        "grau_instrucao_companheiro",
        "vinculo_formal_com_empresa",
        "meses_no_trabalho",
        "qtde_contas_bancarias",
        "qtde_contas_bancarias_especiais",
        "possui_carro",
    }:
        return "socioeconomica"
    if variable in {
        "tipo_residencia",
        "meses_na_residencia",
        "qtde_dependentes",
        "estado_civil",
    }:
        return "perfil_residencial_familiar"
    return "operacional"


def recommended_use(variable: str) -> str:
    if variable in ASTERISK_VARIABLES:
        return "balanceado_com_asterisco"
    return "balanceado"


def build_feature_metadata(features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        variable = base_variable_from_feature(feature)
        rows.append(
            {
                "feature_processada": feature,
                "variavel_original": variable,
                "tipo_tecnico": technical_type(feature, variable),
                "grupo_etico": ethical_group(variable),
                "uso_recomendado": recommended_use(variable),
                "asterisco_performance": variable in ASTERISK_VARIABLES,
            }
        )
    return pd.DataFrame(rows)


def build_audit_table(train: pd.DataFrame) -> pd.DataFrame:
    engineer = EthicalFeatureEngineer().fit(train.drop(columns=[TARGET]))
    with_derived = engineer.transform(train.drop(columns=[TARGET]))

    audit_columns = [
        ID_COL,
        TARGET,
        *SENSITIVE_AUDIT_ONLY,
        *PROXY_AUDIT_ONLY,
        "faixa_etaria",
        "regiao_reside",
        "mora_onde_nasceu",
        "trabalha_onde_reside",
    ]
    audit = pd.concat([train[[ID_COL, TARGET]], with_derived], axis=1)
    audit = audit.loc[:, [column for column in audit_columns if column in audit.columns]]
    return audit.loc[:, ~audit.columns.duplicated()]


def summarize_audit_policy() -> pd.DataFrame:
    rows = []

    for column in SENSITIVE_AUDIT_ONLY:
        rows.append(
            {
                "variavel": column,
                "classificacao": "sensivel_direta",
                "uso": "auditoria_apenas",
            }
        )

    for column in PROXY_AUDIT_ONLY:
        rows.append(
            {
                "variavel": column,
                "classificacao": "proxy_ou_bruta_removida",
                "uso": "auditoria_apenas_ou_derivacao_controlada",
            }
        )

    for column in sorted(ASTERISK_VARIABLES):
        rows.append(
            {
                "variavel": column,
                "classificacao": "feature_derivada_com_asterisco",
                "uso": "entra_balanceado_monitorada",
            }
        )

    return pd.DataFrame(rows)


def validate_processed_matrix(
    X_processed,
    y: pd.Series,
    features: list[str],
    feature_metadata: pd.DataFrame,
) -> dict[str, object]:
    if sparse.issparse(X_processed):
        has_nan = bool(np.isnan(X_processed.data).any())
        matrix_format = X_processed.getformat()
        density = float(X_processed.nnz / (X_processed.shape[0] * X_processed.shape[1]))
    else:
        has_nan = bool(np.isnan(X_processed).any())
        matrix_format = "dense"
        density = float(np.count_nonzero(X_processed) / X_processed.size)

    forbidden_variables = set(SENSITIVE_AUDIT_ONLY + PROXY_AUDIT_ONLY + ["idade"])
    present_forbidden = sorted(
        forbidden_variables & set(feature_metadata["variavel_original"].tolist())
    )

    return {
        "linhas": int(X_processed.shape[0]),
        "colunas": int(X_processed.shape[1]),
        "alvo_linhas": int(len(y)),
        "sem_nan": not has_nan,
        "formato_matriz": matrix_format,
        "densidade": round(density, 6),
        "features_nomeadas": len(features),
        "features_unicas": len(set(features)) == len(features),
        "variaveis_proibidas_na_matriz": present_forbidden,
        "sem_variaveis_proibidas_na_matriz": len(present_forbidden) == 0,
    }


def write_artifacts(
    preprocessor: Pipeline,
    X_processed,
    y: pd.Series,
    features: list[str],
    feature_metadata: pd.DataFrame,
    audit_table: pd.DataFrame,
    metadata: dict[str, object],
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, PIPELINE_PATH)
    sparse.save_npz(
        X_PATH,
        X_processed.tocsr() if sparse.issparse(X_processed) else sparse.csr_matrix(X_processed),
    )
    y.to_csv(Y_PATH, index=False)
    pd.DataFrame({"feature": features}).to_csv(FEATURES_PATH, index=False)
    feature_metadata.to_csv(FEATURE_METADATA_PATH, index=False)
    audit_table.to_csv(AUDIT_PATH, index=False)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def write_report(
    y: pd.Series,
    features: list[str],
    feature_metadata: pd.DataFrame,
    validation: dict[str, object],
    audit_policy: pd.DataFrame,
    metadata: dict[str, object],
) -> None:
    target_summary = (
        y.value_counts()
        .sort_index()
        .rename_axis(TARGET)
        .reset_index(name="quantidade")
    )
    target_summary["percentual"] = (target_summary["quantidade"] / len(y) * 100).round(2)

    group_summary = (
        feature_metadata.groupby(["grupo_etico", "uso_recomendado"])
        .size()
        .reset_index(name="features_processadas")
        .sort_values(["grupo_etico", "uso_recomendado"])
    )

    asterisk_summary = (
        feature_metadata[feature_metadata["asterisco_performance"]]
        .groupby("variavel_original")
        .size()
        .reset_index(name="features_processadas")
        .sort_values("variavel_original")
    )

    content = f"""# Fase 2.1 - Revisao Implementada do Pre-processamento

## Objetivo

Implementar uma versao balanceada do pre-processamento, mantendo variaveis sensiveis e proxies fortes fora da matriz de treino e salvando essas informacoes em tabela separada para auditoria.

## Decisoes Aplicadas

- `sexo`, `nacionalidade` e `estado_onde_nasceu` nao entram no modelo; ficam apenas em `variaveis_auditoria.csv`.
- `idade` bruta nao entra no modelo; foi substituida por `faixa_etaria`.
- A unica geografia direta inicial no conjunto balanceado e `regiao_reside`.
- `estado_onde_reside`, `estado_onde_trabalha`, DDDs e `local_onde_*` ficam fora da matriz de treino.
- `mora_onde_nasceu` e `trabalha_onde_reside` entram provisoriamente como features de estabilidade/mobilidade, marcadas com asterisco de performance.
- O criterio numerico de baixa perda de performance continua reservado para refining/modelagem.

## Artefatos Gerados

- `artifacts/fase2_revisao/preprocessador_balanceado.joblib`
- `artifacts/fase2_revisao/X_treino_balanceado.npz`
- `artifacts/fase2_revisao/y_treino.csv`
- `artifacts/fase2_revisao/features_balanceadas.csv`
- `artifacts/fase2_revisao/feature_metadata.csv`
- `artifacts/fase2_revisao/variaveis_auditoria.csv`
- `artifacts/fase2_revisao/metadata.json`

## Politica de Auditoria

{markdown_table(audit_policy)}

## Resumo Por Grupo Etico

{markdown_table(group_summary)}

## Features Com Asterisco

{markdown_table(asterisk_summary)}

## Distribuicao do Alvo

{markdown_table(target_summary)}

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
| Variaveis proibidas na matriz | `{validation["variaveis_proibidas_na_matriz"]}` |
| Sem variaveis proibidas na matriz | `{validation["sem_variaveis_proibidas_na_matriz"]}` |

## Faixas Etarias

Faixas usadas:

{", ".join(metadata["age_labels"])}

## Encaminhamento

A Fase 3 deve usar `feature_metadata.csv` para agrupar importancia por variavel original e por grupo etico. As features com `asterisco_performance = True` devem aparecer explicitamente nos relatorios e ser avaliadas em ablacoe/refining.
"""

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    RELATORIO_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    train = read_train()
    y = train[TARGET].copy()
    X = train.drop(columns=[TARGET])

    preprocessor = build_preprocessor(X)
    X_processed = preprocessor.fit_transform(X, y)
    features = feature_names(preprocessor)
    feature_metadata = build_feature_metadata(features)
    audit_table = build_audit_table(train)
    validation = validate_processed_matrix(X_processed, y, features, feature_metadata)
    audit_policy = summarize_audit_policy()

    engineer = preprocessor.named_steps["feature_engineering"]
    metadata = {
        "random_state": RANDOM_STATE,
        "target": TARGET,
        "id_column": ID_COL,
        "input_rows": int(train.shape[0]),
        "input_columns": int(train.shape[1]),
        "pipeline_version": "fase2_revisao_balanceada",
        "sensitive_audit_only": SENSITIVE_AUDIT_ONLY,
        "proxy_audit_only": PROXY_AUDIT_ONLY,
        "constant_or_non_predictive": CONSTANT_OR_NON_PREDICTIVE,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "log_columns": LOG_COLUMNS,
        "outlier_columns": OUTLIER_COLUMNS,
        "asterisk_variables": sorted(ASTERISK_VARIABLES),
        "age_labels": EthicalFeatureEngineer.AGE_LABELS,
        "outlier_thresholds_p99": engineer.outlier_thresholds_,
        "validation": validation,
    }

    write_artifacts(
        preprocessor=preprocessor,
        X_processed=X_processed,
        y=y,
        features=features,
        feature_metadata=feature_metadata,
        audit_table=audit_table,
        metadata=metadata,
    )
    write_report(y, features, feature_metadata, validation, audit_policy, metadata)

    print("Fase 2.1 concluida.")
    print(f"Pipeline: {PIPELINE_PATH.relative_to(ROOT)}")
    print(f"Matriz balanceada: {X_PATH.relative_to(ROOT)}")
    print(f"Tabela de auditoria: {AUDIT_PATH.relative_to(ROOT)}")
    print(f"Relatorio: {RELATORIO_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
