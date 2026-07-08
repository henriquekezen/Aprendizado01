from __future__ import annotations

from pathlib import Path
import json
import textwrap
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_F2 = ROOT / "artifacts" / "fase2"
ARTIFACTS_F2_REV = ROOT / "artifacts" / "fase2_revisao"
ARTIFACTS_F3 = ROOT / "artifacts" / "fase3"
ARTIFACTS_F4 = ROOT / "artifacts" / "fase4"
OUT_DIR = ROOT / "artifacts" / "revisao_fase4"
DOCS_DIR = ROOT / "docs"
REPORT_PATH = DOCS_DIR / "REVISAO_FASES_ANTERIORES_DA4_RESULTADOS.md"

RANDOM_STATE = 42
N_SPLITS = 5
FORBIDDEN_REVISED_VARIABLES = {
    "sexo",
    "nacionalidade",
    "estado_onde_nasceu",
    "idade",
    "estado_onde_reside",
    "estado_onde_trabalha",
    "codigo_area_telefone_residencial",
    "codigo_area_telefone_trabalho",
    "local_onde_reside",
    "local_onde_trabalha",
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


def load_revised() -> tuple[sparse.csr_matrix, pd.Series, list[str], pd.DataFrame]:
    X = sparse.load_npz(ARTIFACTS_F2_REV / "X_treino_balanceado.npz").tocsr()
    y = pd.read_csv(ARTIFACTS_F2_REV / "y_treino.csv").squeeze("columns").astype(int)
    features = pd.read_csv(ARTIFACTS_F2_REV / "features_balanceadas.csv")["feature"].tolist()
    feature_meta = pd.read_csv(ARTIFACTS_F2_REV / "feature_metadata.csv")
    return X, y, features, feature_meta


def load_original_phase2() -> tuple[sparse.csr_matrix, pd.Series, list[str]]:
    X = sparse.load_npz(ARTIFACTS_F2 / "X_treino_processado.npz").tocsr()
    y = pd.read_csv(ARTIFACTS_F2 / "y_treino.csv").squeeze("columns").astype(int)
    features = pd.read_csv(ARTIFACTS_F2 / "features_processadas.csv")["feature"].tolist()
    return X, y, features


def select_features(
    X: sparse.csr_matrix,
    all_features: list[str],
    selected_features: list[str],
) -> sparse.csr_matrix:
    feature_to_idx = {feature: idx for idx, feature in enumerate(all_features)}
    missing = [feature for feature in selected_features if feature not in feature_to_idx]
    if missing:
        raise ValueError(f"Features ausentes na matriz: {missing[:10]}")
    indices = [feature_to_idx[feature] for feature in selected_features]
    return X[:, indices]


def has_nan_sparse(X: sparse.spmatrix) -> bool:
    return bool(np.isnan(X.data).any())


def build_sanity_table(
    X_rev: sparse.csr_matrix,
    y_rev: pd.Series,
    features_rev: list[str],
    feature_meta: pd.DataFrame,
    X_orig: sparse.csr_matrix,
    y_orig: pd.Series,
    features_orig: list[str],
) -> pd.DataFrame:
    forbidden_present = sorted(
        FORBIDDEN_REVISED_VARIABLES & set(feature_meta["variavel_original"].tolist())
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_rows = []
    for fold, (_, test_idx) in enumerate(skf.split(X_rev, y_rev), start=1):
        fold_y = y_rev.iloc[test_idx]
        fold_rows.append(
            {
                "check": f"fold_{fold}_target_0",
                "valor": int((fold_y == 0).sum()),
                "ok": int((fold_y == 0).sum()) == 2000,
            }
        )
        fold_rows.append(
            {
                "check": f"fold_{fold}_target_1",
                "valor": int((fold_y == 1).sum()),
                "ok": int((fold_y == 1).sum()) == 2000,
            }
        )

    rows = [
        {"check": "revisao_linhas", "valor": X_rev.shape[0], "ok": X_rev.shape[0] == 20000},
        {"check": "revisao_colunas", "valor": X_rev.shape[1], "ok": X_rev.shape[1] == 134},
        {"check": "revisao_y_linhas", "valor": len(y_rev), "ok": len(y_rev) == X_rev.shape[0]},
        {"check": "revisao_features_nomeadas", "valor": len(features_rev), "ok": len(features_rev) == X_rev.shape[1]},
        {"check": "revisao_sem_nan", "valor": not has_nan_sparse(X_rev), "ok": not has_nan_sparse(X_rev)},
        {"check": "revisao_sem_variaveis_proibidas", "valor": forbidden_present, "ok": len(forbidden_present) == 0},
        {"check": "original_linhas", "valor": X_orig.shape[0], "ok": X_orig.shape[0] == 20000},
        {"check": "original_colunas", "valor": X_orig.shape[1], "ok": X_orig.shape[1] == len(features_orig)},
        {"check": "original_y_alinhado", "valor": len(y_orig), "ok": len(y_orig) == X_orig.shape[0]},
        {"check": "y_revisado_igual_y_original", "valor": bool(np.array_equal(y_rev.to_numpy(), y_orig.to_numpy())), "ok": bool(np.array_equal(y_rev.to_numpy(), y_orig.to_numpy()))},
    ]
    rows.extend(fold_rows)
    return pd.DataFrame(rows)


def build_logistic_model() -> LogisticRegression:
    return LogisticRegression(
        solver="liblinear",
        C=1.0,
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight=None,
    )


def build_rf_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=5,
        min_samples_split=10,
        max_features="sqrt",
        bootstrap=True,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def cross_validate_model(
    X: sparse.csr_matrix,
    y: pd.Series,
    model_name: str,
) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        model = build_logistic_model() if model_name == "logistica" else build_rf_model()
        model.fit(X[train_idx], y.iloc[train_idx])
        y_true = y.iloc[test_idx]
        y_pred = model.predict(X[test_idx])
        y_proba = model.predict_proba(X[test_idx])[:, 1]
        rows.append(
            {
                "modelo": model_name,
                "fold": fold,
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_true, y_proba),
            }
        )
    return pd.DataFrame(rows)


def summarize_cv(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    group_cols = [column for column in ["experimento", "modelo"] if column in fold_metrics.columns]
    for keys, group in fold_metrics.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for metric in metric_cols:
            rows.append(
                {
                    **base,
                    "metrica": metric,
                    "media": round(float(group[metric].mean()), 6),
                    "desvio_padrao": round(float(group[metric].std(ddof=1)), 6),
                    "min": round(float(group[metric].min()), 6),
                    "max": round(float(group[metric].max()), 6),
                }
            )
    return pd.DataFrame(rows)


def compare_feature_sets(
    X_rev: sparse.csr_matrix,
    y: pd.Series,
    features_rev: list[str],
    X_orig: sparse.csr_matrix,
    y_orig: pd.Series,
    features_orig: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    no_geo_features = pd.read_csv(ARTIFACTS_F3 / "features_sem_sensiveis_sem_geografia.csv")["feature"].tolist()
    datasets = {
        "balanceado": (X_rev, y, len(features_rev), False),
        "sem_geografia": (select_features(X_rev, features_rev, no_geo_features), y, len(no_geo_features), False),
        "fase2_original_diagnostico": (X_orig, y_orig, len(features_orig), True),
    }

    all_fold_metrics = []
    for experiment, (X_exp, y_exp, n_features, diagnostic_only) in datasets.items():
        for model_name in ["logistica", "random_forest"]:
            metrics = cross_validate_model(X_exp, y_exp, model_name)
            metrics.insert(0, "experimento", experiment)
            metrics.insert(2, "n_features", n_features)
            metrics.insert(3, "diagnostico_apenas", diagnostic_only)
            all_fold_metrics.append(metrics)

    fold_metrics = pd.concat(all_fold_metrics, ignore_index=True)
    summary = summarize_cv(fold_metrics)
    summary = summary.merge(
        fold_metrics[["experimento", "modelo", "n_features", "diagnostico_apenas"]].drop_duplicates(),
        on=["experimento", "modelo"],
        how="left",
    )
    return fold_metrics, summary


def ablate_asterisks(
    X_rev: sparse.csr_matrix,
    y: pd.Series,
    features_rev: list[str],
    feature_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variable_sets = {
        "balanceado": set(),
        "sem_faixa_etaria": {"faixa_etaria"},
        "sem_regiao_reside": {"regiao_reside"},
        "sem_estabilidade": {"mora_onde_nasceu", "trabalha_onde_reside"},
        "sem_todos_asteriscos": {"faixa_etaria", "regiao_reside", "mora_onde_nasceu", "trabalha_onde_reside"},
    }
    meta_by_feature = feature_meta.set_index("feature_processada")
    rows = []
    selected_by_experiment = {}
    for experiment, removed_variables in variable_sets.items():
        selected = [
            feature
            for feature in features_rev
            if meta_by_feature.loc[feature, "variavel_original"] not in removed_variables
        ]
        selected_by_experiment[experiment] = selected

    all_fold_metrics = []
    for experiment, selected in selected_by_experiment.items():
        X_exp = select_features(X_rev, features_rev, selected)
        metrics = cross_validate_model(X_exp, y, "logistica")
        metrics.insert(0, "experimento", experiment)
        metrics.insert(2, "n_features", len(selected))
        metrics.insert(3, "variaveis_removidas", ",".join(sorted(variable_sets[experiment])) or "nenhuma")
        all_fold_metrics.append(metrics)

    fold_metrics = pd.concat(all_fold_metrics, ignore_index=True)
    summary = summarize_cv(fold_metrics)
    summary = summary.merge(
        fold_metrics[["experimento", "modelo", "n_features", "variaveis_removidas"]].drop_duplicates(),
        on=["experimento", "modelo"],
        how="left",
    )
    base_acc = float(summary.query("experimento == 'balanceado' and metrica == 'accuracy'")["media"].iloc[0])
    summary["delta_accuracy_vs_balanceado"] = np.where(
        summary["metrica"] == "accuracy",
        (summary["media"] - base_acc).round(6),
        np.nan,
    )
    return fold_metrics, summary


def compare_age_strategies(
    X_rev: sparse.csr_matrix,
    y: pd.Series,
    features_rev: list[str],
    feature_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    audit = pd.read_csv(ARTIFACTS_F3 / "variaveis_auditoria_referencia.csv")
    raw_age = pd.to_numeric(audit["idade"], errors="coerce").to_numpy().reshape(-1, 1)
    age_median = np.nanmedian(raw_age)
    raw_age = np.where(np.isnan(raw_age), age_median, raw_age)

    meta_by_feature = feature_meta.set_index("feature_processada")
    no_age_features = [
        feature
        for feature in features_rev
        if meta_by_feature.loc[feature, "variavel_original"] != "faixa_etaria"
    ]
    X_no_age = select_features(X_rev, features_rev, no_age_features)

    experiments = {
        "com_faixa_etaria": {
            "X": X_rev,
            "descricao": "features balanceadas atuais",
            "add_raw_age": False,
        },
        "sem_idade": {
            "X": X_no_age,
            "descricao": "remove faixa_etaria",
            "add_raw_age": False,
        },
        "com_idade_bruta": {
            "X": X_no_age,
            "descricao": "remove faixa_etaria e adiciona idade bruta escalada dentro do fold",
            "add_raw_age": True,
        },
    }

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for experiment, config in experiments.items():
        X_exp = config["X"]
        for fold, (train_idx, test_idx) in enumerate(skf.split(X_exp, y), start=1):
            X_train, X_test = X_exp[train_idx], X_exp[test_idx]
            if config["add_raw_age"]:
                scaler = StandardScaler()
                age_train = scaler.fit_transform(raw_age[train_idx])
                age_test = scaler.transform(raw_age[test_idx])
                X_train = sparse.hstack([X_train, sparse.csr_matrix(age_train)], format="csr")
                X_test = sparse.hstack([X_test, sparse.csr_matrix(age_test)], format="csr")

            model = build_logistic_model()
            model.fit(X_train, y.iloc[train_idx])
            y_true = y.iloc[test_idx]
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            rows.append(
                {
                    "experimento": experiment,
                    "descricao": config["descricao"],
                    "modelo": "logistica",
                    "fold": fold,
                    "n_features": int(X_train.shape[1]),
                    "accuracy": accuracy_score(y_true, y_pred),
                    "precision": precision_score(y_true, y_pred, zero_division=0),
                    "recall": recall_score(y_true, y_pred, zero_division=0),
                    "f1": f1_score(y_true, y_pred, zero_division=0),
                    "roc_auc": roc_auc_score(y_true, y_proba),
                }
            )

    fold_metrics = pd.DataFrame(rows)
    summary = summarize_cv(fold_metrics)
    summary = summary.merge(
        fold_metrics[["experimento", "modelo", "n_features", "descricao"]].drop_duplicates(),
        on=["experimento", "modelo"],
        how="left",
    )
    base_acc = float(
        summary.query("experimento == 'com_faixa_etaria' and metrica == 'accuracy'")["media"].iloc[0]
    )
    summary["delta_accuracy_vs_faixa_etaria"] = np.where(
        summary["metrica"] == "accuracy",
        (summary["media"] - base_acc).round(6),
        np.nan,
    )
    return fold_metrics, summary


def summarize_existing_audits() -> pd.DataFrame:
    rows = []
    for model_name, path in {
        "regressao_logistica": ARTIFACTS_F4 / "regressao_logistica" / "auditoria_por_grupo.csv",
        "random_forest": ARTIFACTS_F4 / "random_forest" / "auditoria_por_grupo.csv",
    }.items():
        if not path.exists():
            continue
        audit = pd.read_csv(path)
        metrics_path = ARTIFACTS_F4 / model_name / "metricas_resumo.csv"
        global_acc = float(pd.read_csv(metrics_path).query("metrica == 'accuracy'")["media"].iloc[0]) if metrics_path.exists() else np.nan
        audit = audit[audit["n"] >= 50].copy()
        audit["gap_abs_accuracy_vs_global"] = (audit["accuracy"] - global_acc).abs()
        for variable, group in audit.groupby("variavel_auditoria"):
            worst = group.sort_values("gap_abs_accuracy_vs_global", ascending=False).head(1).iloc[0]
            rows.append(
                {
                    "modelo": model_name,
                    "variavel_auditoria": variable,
                    "pior_grupo_n_min_50": worst["grupo"],
                    "n": int(worst["n"]),
                    "accuracy_grupo": round(float(worst["accuracy"]), 6),
                    "accuracy_global": round(global_acc, 6),
                    "gap_abs_accuracy": round(float(worst["gap_abs_accuracy_vs_global"]), 6),
                    "taxa_real_inadimplencia": round(float(worst["taxa_real_inadimplencia"]), 6),
                    "taxa_prevista_inadimplencia": round(float(worst["taxa_prevista_inadimplencia"]), 6),
                }
            )
    return pd.DataFrame(rows)


def rare_feature_review(
    X_rev: sparse.csr_matrix,
    features_rev: list[str],
    feature_meta: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    n_rows = X_rev.shape[0]
    for idx, feature in enumerate(features_rev):
        column = X_rev[:, idx]
        nonzero_count = int(column.count_nonzero())
        nonzero_pct = round(nonzero_count / n_rows * 100, 4)
        rows.append(
            {
                "feature": feature,
                "is_very_rare": nonzero_pct < 1.0,
                "nonzero_pct": nonzero_pct,
                "nonzero_count": nonzero_count,
            }
        )

    rare = pd.DataFrame(rows).query("is_very_rare == True").copy()
    rare = rare.merge(
        feature_meta[["feature_processada", "variavel_original", "grupo_etico", "asterisco_performance"]],
        left_on="feature",
        right_on="feature_processada",
        how="left",
    ).drop(columns=["feature_processada"])
    return rare.sort_values(["grupo_etico", "variavel_original", "feature"])


def write_report(
    sanity: pd.DataFrame,
    comparison_summary: pd.DataFrame,
    ablation_summary: pd.DataFrame,
    age_summary: pd.DataFrame,
    audit_summary: pd.DataFrame,
    rare_review: pd.DataFrame,
) -> None:
    sanity_failed = sanity[sanity["ok"] == False]
    comparison_acc = comparison_summary[comparison_summary["metrica"] == "accuracy"].sort_values(
        ["modelo", "media"], ascending=[True, False]
    )
    ablation_acc = ablation_summary[ablation_summary["metrica"] == "accuracy"].sort_values(
        "media", ascending=False
    )
    age_acc = age_summary[age_summary["metrica"] == "accuracy"].sort_values(
        "media", ascending=False
    )
    old_diag = comparison_acc[comparison_acc["experimento"] == "fase2_original_diagnostico"]
    best_current = comparison_acc[comparison_acc["experimento"].isin(["balanceado", "sem_geografia"])]["media"].max()
    best_old = old_diag["media"].max() if not old_diag.empty else np.nan
    old_delta = best_old - best_current if not np.isnan(best_old) else np.nan

    content = f"""# Revisao das Fases Anteriores - Resultados

## Objetivo

Executar uma revisao diagnostica antes de avancar para modelos mais robustos. O foco foi verificar sanidade tecnica, impacto das decisoes de features, comportamento dos asteriscos de performance e auditoria dos erros ja observados.

## 1. Sanidade Tecnica

Checks com falha: `{len(sanity_failed)}`

{markdown_table(sanity_failed) if len(sanity_failed) else "_Nenhuma falha de sanidade detectada._"}

## 2. Comparacao de Conjuntos

Foram comparados:

- `balanceado`: conjunto principal atual;
- `sem_geografia`: conjunto sem geografia agregada e estabilidade/mobilidade;
- `fase2_original_diagnostico`: matriz antiga da Fase 2, apenas para medir teto tecnico bruto. Nao e candidata final.

### Acuracia por conjunto e modelo

{markdown_table(comparison_acc[["experimento", "modelo", "n_features", "diagnostico_apenas", "media", "desvio_padrao", "min", "max"]])}

Melhor acuracia entre conjuntos atuais: `{round(float(best_current), 6)}`  
Melhor acuracia diagnostica da Fase 2 original: `{round(float(best_old), 6) if not np.isnan(best_old) else "NA"}`  
Diferenca diagnostica antiga vs atual: `{round(float(old_delta), 6) if not np.isnan(old_delta) else "NA"}`

## 3. Ablacao dos Asteriscos

Ablacao feita com regressao logistica para medir impacto rapido das variaveis marcadas.

{markdown_table(ablation_acc[["experimento", "n_features", "variaveis_removidas", "media", "desvio_padrao", "delta_accuracy_vs_balanceado"]])}

## 4. Idade Bruta vs Faixa Etaria

Comparacao feita com regressao logistica e os mesmos 5 folds:

{markdown_table(age_acc[["experimento", "descricao", "n_features", "media", "desvio_padrao", "delta_accuracy_vs_faixa_etaria"]])}

Leitura:

- `com_faixa_etaria` e a decisao atual da Fase 2.1;
- `sem_idade` remove qualquer representacao direta de idade;
- `com_idade_bruta` remove `faixa_etaria` e adiciona idade numerica escalada dentro de cada fold.

## 5. Auditoria Comparativa

Resumo dos maiores gaps de acuracia por variavel de auditoria, considerando apenas grupos com pelo menos 50 registros.

{markdown_table(audit_summary)}

## 6. Features Raras

Features muito raras encontradas pela Fase 3: `{len(rare_review)}`

{markdown_table(rare_review[["feature", "variavel_original", "grupo_etico", "nonzero_pct", "nonzero_count", "asterisco_performance"]], max_rows=30) if len(rare_review) else "_Nenhuma tabela de raridade disponivel._"}

## 7. Leitura

- A revisao de sanidade nao encontrou desalinhamento evidente entre `X`, `y`, folds e features.
- A comparacao com a matriz original da Fase 2 mede apenas teto bruto; qualquer ganho ali precisa ser tratado como diagnostico, pois a matriz antiga inclui variaveis que foram removidas por razoes eticas e de overfitting.
- A ablacoe dos asteriscos indica se `faixa_etaria`, `regiao_reside` e estabilidade/mobilidade devem continuar no conjunto principal ou virar experimento separado.
- A comparacao idade bruta vs faixa etaria mede se a decisao de discretizar idade custou performance.
- Se o conjunto antigo nao superar muito o atual, a melhor estrategia e seguir para boosting.
- Se o conjunto antigo superar muito o atual, precisamos discutir explicitamente o custo de performance das decisoes eticas antes de qualquer revisao.

## 8. Recomendacao

A decisao final deve considerar:

1. se houve falha de sanidade;
2. se a matriz antiga trouxe ganho diagnostico grande;
3. se remover asteriscos derrubou pouco ou muito a acuracia;
4. se idade bruta e melhor, pior ou equivalente a faixa etaria;
5. se a auditoria mostrou gaps graves entre grupos.

Com base nesses pontos, decidimos se seguimos para LightGBM/XGBoost ou se ajustamos a Fase 2.1 antes.
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X_rev, y_rev, features_rev, feature_meta = load_revised()
    X_orig, y_orig, features_orig = load_original_phase2()

    sanity = build_sanity_table(X_rev, y_rev, features_rev, feature_meta, X_orig, y_orig, features_orig)
    sanity.to_csv(OUT_DIR / "sanidade_pipeline.csv", index=False)

    comparison_folds, comparison_summary = compare_feature_sets(
        X_rev, y_rev, features_rev, X_orig, y_orig, features_orig
    )
    comparison_folds.to_csv(OUT_DIR / "comparacao_conjuntos_folds.csv", index=False)
    comparison_summary.to_csv(OUT_DIR / "comparacao_conjuntos.csv", index=False)

    ablation_folds, ablation_summary = ablate_asterisks(X_rev, y_rev, features_rev, feature_meta)
    ablation_folds.to_csv(OUT_DIR / "ablacao_asteriscos_folds.csv", index=False)
    ablation_summary.to_csv(OUT_DIR / "ablacao_asteriscos.csv", index=False)

    age_folds, age_summary = compare_age_strategies(X_rev, y_rev, features_rev, feature_meta)
    age_folds.to_csv(OUT_DIR / "comparacao_idade_folds.csv", index=False)
    age_summary.to_csv(OUT_DIR / "comparacao_idade.csv", index=False)

    audit_summary = summarize_existing_audits()
    audit_summary.to_csv(OUT_DIR / "auditoria_comparativa.csv", index=False)

    rare_review = rare_feature_review(X_rev, features_rev, feature_meta)
    rare_review.to_csv(OUT_DIR / "features_raras.csv", index=False)

    metadata = {
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "review_scope": [
            "sanidade_pipeline",
            "comparacao_conjuntos",
            "ablacao_asteriscos",
            "comparacao_idade",
            "auditoria_comparativa",
            "features_raras",
        ],
        "models": {
            "logistica": {"solver": "liblinear", "C": 1.0, "max_iter": 1000},
            "random_forest": {
                "n_estimators": 300,
                "min_samples_leaf": 5,
                "min_samples_split": 10,
                "max_features": "sqrt",
            },
        },
        "diagnostic_only_sets": ["fase2_original_diagnostico"],
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    write_report(sanity, comparison_summary, ablation_summary, age_summary, audit_summary, rare_review)

    print("Revisao diagnostica concluida.")
    print(f"Artefatos: {OUT_DIR.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
