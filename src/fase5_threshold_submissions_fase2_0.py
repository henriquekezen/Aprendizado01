from __future__ import annotations

from pathlib import Path
import json
import textwrap

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_SOURCE = ROOT / "artifacts" / "fase5" / "lightgbm_fase2_0_original"
ARTIFACTS_DIR = ROOT / "artifacts" / "fase5" / "thresholds_lightgbm_fase2_0"
SUBMISSIONS_DIR = ROOT / "submissions"
DOCS_DIR = ROOT / "docs"

PROBABILITIES_PATH = ARTIFACTS_SOURCE / "probabilidades_teste.csv"
METADATA_SOURCE_PATH = ARTIFACTS_SOURCE / "metadata.json"
SUMMARY_PATH = ARTIFACTS_DIR / "resumo_thresholds.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
REPORT_PATH = DOCS_DIR / "FASE5_THRESHOLDS_LIGHTGBM_FASE2_0.md"

ID_COL = "id_solicitante"
TARGET = "inadimplente"

THRESHOLDS = [
    0.47,
    0.48,
    0.49,
    0.50,
    0.51,
    0.52,
    0.53,
    0.54,
    0.55,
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


def threshold_slug(threshold: float) -> str:
    return f"{int(round(threshold * 100)):03d}"


def build_submissions(probabilities: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for threshold in THRESHOLDS:
        predictions = (probabilities["prob_inadimplente"] >= threshold).astype(int)
        submission = pd.DataFrame(
            {
                ID_COL: probabilities[ID_COL],
                TARGET: predictions,
            }
        )

        filename = f"submissao_lightgbm_fase2_0_thr_{threshold_slug(threshold)}.csv"
        output_path = SUBMISSIONS_DIR / filename
        submission.to_csv(output_path, index=False)

        counts = predictions.value_counts().to_dict()
        zeros = int(counts.get(0, 0))
        ones = int(counts.get(1, 0))
        rows.append(
            {
                "threshold": threshold,
                "arquivo": output_path.relative_to(ROOT).as_posix(),
                "classe_0": zeros,
                "classe_1": ones,
                "classe_0_pct": round(zeros / len(submission) * 100, 2),
                "classe_1_pct": round(ones / len(submission) * 100, 2),
                "mudancas_vs_050": None,
            }
        )

    summary = pd.DataFrame(rows)
    baseline = pd.read_csv(SUBMISSIONS_DIR / "submissao_lightgbm_fase2_0_thr_050.csv")
    baseline_pred = baseline[TARGET]
    for idx, row in summary.iterrows():
        current = pd.read_csv(ROOT / row["arquivo"])[TARGET]
        summary.loc[idx, "mudancas_vs_050"] = int((current != baseline_pred).sum())

    return summary


def write_report(summary: pd.DataFrame, source_metadata: dict[str, object]) -> None:
    content = f"""# Fase 5 - Thresholds LightGBM Fase 2.0

## Objetivo

Gerar varias submissoes alterando apenas o threshold do melhor modelo atual: LightGBM com Fase 2.0 original.

## Modelo Base

- Modelo: `LightGBM`
- Base: `fase2_0_original`
- Submissao original: `submissions/submissao_lightgbm_fase2_0_original.csv`
- Threshold original: `0.50`
- Placar informado pelo usuario: `60.64%`
- Features: `{source_metadata.get("n_features")}`
- Arvores: `{source_metadata.get("n_estimators")}`

## Arquivos Gerados

{markdown_table(summary)}

## Como Usar

Suba os CSVs no sistema e anote o placar de cada threshold. Se houver limite de submits, priorize:

1. `submissions/submissao_lightgbm_fase2_0_thr_051.csv`
2. `submissions/submissao_lightgbm_fase2_0_thr_052.csv`
3. `submissions/submissao_lightgbm_fase2_0_thr_049.csv`

## Leitura

Threshold maior reduz a quantidade de previsoes `1`. Threshold menor aumenta a quantidade de previsoes `1`.

Como o arquivo original marcou 53.22% como `1`, os thresholds acima de `0.50` testam se o modelo estava acusando inadimplencia demais.
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    probabilities = pd.read_csv(PROBABILITIES_PATH)
    required_columns = {ID_COL, "prob_inadimplente"}
    if not required_columns.issubset(probabilities.columns):
        raise ValueError(f"Arquivo de probabilidades precisa conter: {sorted(required_columns)}")

    source_metadata = json.loads(METADATA_SOURCE_PATH.read_text(encoding="utf-8"))
    summary = build_submissions(probabilities)
    summary.to_csv(SUMMARY_PATH, index=False)

    metadata = {
        "modelo_base": "lightgbm_fase2_0_original",
        "probabilities_source": str(PROBABILITIES_PATH.relative_to(ROOT)),
        "thresholds": THRESHOLDS,
        "n_rows": int(len(probabilities)),
        "summary": summary.to_dict(orient="records"),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(summary, source_metadata)

    print("Submissoes por threshold geradas.")
    print(f"Resumo: {SUMMARY_PATH.relative_to(ROOT)}")
    print(f"Relatorio: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
