from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
GRAFICOS_DIR = ROOT / "graficos" / "fase1"

TREINO_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
DICIONARIO_PATH = DATA_DIR / "dicionario_de_dados.xlsx"
EXEMPLO_RESPOSTAS_PATH = DATA_DIR / "exemplo_arquivo_respostas.csv"
RELATORIO_PATH = DOCS_DIR / "FASE1_EXPLORACAO.md"

TARGET = "inadimplente"
ID_COL = "id_solicitante"

NUMERIC_QUANTITATIVE = {
    "idade",
    "qtde_dependentes",
    "meses_na_residencia",
    "renda_mensal_regular",
    "renda_extra",
    "qtde_contas_bancarias",
    "qtde_contas_bancarias_especiais",
    "valor_patrimonio_pessoal",
    "meses_no_trabalho",
}

CATEGORICAL_CODED = {
    "produto_solicitado",
    "dia_vencimento",
    "tipo_endereco",
    "estado_civil",
    "grau_instrucao",
    "nacionalidade",
    "codigo_area_telefone_residencial",
    "tipo_residencia",
    "profissao",
    "ocupacao",
    "profissao_companheiro",
    "grau_instrucao_companheiro",
    "local_onde_reside",
    "local_onde_trabalha",
    "codigo_area_telefone_trabalho",
}

CATEGORICAL_NOMINAL = {
    "forma_envio_solicitacao",
    "sexo",
    "estado_onde_nasceu",
    "estado_onde_reside",
    "possui_telefone_residencial",
    "possui_telefone_celular",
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
}


def pct(series: pd.Series) -> pd.Series:
    return (series * 100).round(2)


def classify_column(column: str) -> tuple[str, str]:
    if column == ID_COL:
        return "identificador", "nao_preditiva"
    if column == TARGET:
        return "alvo", "binaria"
    if column in NUMERIC_QUANTITATIVE:
        return "atributo", "numerica_quantitativa"
    if column in CATEGORICAL_CODED:
        return "atributo", "categorica_codificada"
    if column in CATEGORICAL_NOMINAL:
        return "atributo", "categorica_nominal_binaria"
    return "atributo", "revisar_manual"


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TREINO_PATH, sep=",")
    dictionary = pd.read_excel(DICIONARIO_PATH, sheet_name="Conjunto de Treinamento")
    sample_submission = pd.read_csv(EXEMPLO_RESPOSTAS_PATH, sep=",")
    return train, dictionary, sample_submission


def build_variable_summary(train: pd.DataFrame, dictionary: pd.DataFrame) -> pd.DataFrame:
    dict_by_name = dictionary.set_index("Nome da Variável")
    rows = []

    for column in train.columns:
        role, suggested_kind = classify_column(column)
        rows.append(
            {
                "variavel": column,
                "papel": role,
                "tipo_sugerido": suggested_kind,
                "dtype_pandas": str(train[column].dtype),
                "faltantes": int(train[column].isna().sum()),
                "faltantes_pct": round(train[column].isna().mean() * 100, 2),
                "valores_unicos": int(train[column].nunique(dropna=False)),
                "conteudo_dicionario": dict_by_name.loc[column, "Conteúdo"]
                if column in dict_by_name.index
                else "",
            }
        )

    return pd.DataFrame(rows)


def validate_inputs(
    train: pd.DataFrame, dictionary: pd.DataFrame, sample_submission: pd.DataFrame
) -> dict[str, object]:
    dictionary_columns = dictionary["Nome da Variável"].astype(str).tolist()
    train_columns = train.columns.astype(str).tolist()

    return {
        "train_shape": train.shape,
        "sample_submission_shape": sample_submission.shape,
        "target_exists": TARGET in train.columns,
        "id_exists": ID_COL in train.columns,
        "duplicate_ids": int(train[ID_COL].duplicated().sum()) if ID_COL in train.columns else None,
        "dictionary_matches_train_columns": dictionary_columns == train_columns,
        "columns_only_in_train": sorted(set(train_columns) - set(dictionary_columns)),
        "columns_only_in_dictionary": sorted(set(dictionary_columns) - set(train_columns)),
        "sample_submission_columns": sample_submission.columns.tolist(),
    }


def save_target_distribution(train: pd.DataFrame) -> Path:
    output = GRAFICOS_DIR / "distribuicao_alvo.png"
    counts = train[TARGET].value_counts().sort_index()

    plt.figure(figsize=(7, 4.5))
    ax = sns.barplot(x=counts.index.astype(str), y=counts.values, color="#3a7ca5")
    ax.set_title("Distribuicao da variavel alvo")
    ax.set_xlabel("inadimplente")
    ax.set_ylabel("Quantidade")

    total = counts.sum()
    for i, value in enumerate(counts.values):
        ax.text(i, value, f"{value}\n{value / total:.1%}", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(output, dpi=140)
    plt.close()
    return output


def save_missing_values_chart(variable_summary: pd.DataFrame) -> Path:
    output = GRAFICOS_DIR / "valores_faltantes.png"
    missing = variable_summary[variable_summary["faltantes"] > 0].sort_values(
        "faltantes", ascending=True
    )

    plt.figure(figsize=(9, 4.8))
    ax = sns.barplot(data=missing, y="variavel", x="faltantes_pct", color="#c75146")
    ax.set_title("Percentual de valores faltantes por coluna")
    ax.set_xlabel("Faltantes (%)")
    ax.set_ylabel("")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", padding=3)

    plt.tight_layout()
    plt.savefig(output, dpi=140)
    plt.close()
    return output


def save_numeric_histograms(train: pd.DataFrame) -> Path:
    output = GRAFICOS_DIR / "histogramas_numericos.png"
    columns = ["idade", "renda_mensal_regular", "renda_extra", "valor_patrimonio_pessoal"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.flatten()

    for ax, column in zip(axes, columns):
        data = train[column].dropna()
        plot_data = data
        title = column

        if column != "idade" and len(data) > 0:
            upper = data.quantile(0.99)
            plot_data = data[data <= upper]
            title = f"{column} (ate p99)"

        sns.histplot(plot_data, bins=35, ax=ax, color="#2f9c95")
        ax.set_title(title)
        ax.set_xlabel(column)
        ax.set_ylabel("Frequencia")

    plt.tight_layout()
    plt.savefig(output, dpi=140)
    plt.close()
    return output


def save_categorical_counts(train: pd.DataFrame) -> Path:
    output = GRAFICOS_DIR / "contagens_categoricas.png"
    columns = [
        "produto_solicitado",
        "forma_envio_solicitacao",
        "sexo",
        "estado_civil",
        "tipo_residencia",
        "nacionalidade",
        "possui_email",
        "possui_carro",
    ]

    fig, axes = plt.subplots(4, 2, figsize=(12, 13))
    axes = axes.flatten()

    for ax, column in zip(axes, columns):
        counts = train[column].astype("object").fillna("NaN").value_counts().head(10)
        sns.barplot(x=counts.values, y=counts.index.astype(str), ax=ax, color="#6a8d39")
        ax.set_title(column)
        ax.set_xlabel("Quantidade")
        ax.set_ylabel("")

    plt.tight_layout()
    plt.savefig(output, dpi=140)
    plt.close()
    return output


def save_financial_boxplots(train: pd.DataFrame) -> Path:
    output = GRAFICOS_DIR / "boxplots_financeiros.png"
    columns = ["renda_mensal_regular", "renda_extra", "valor_patrimonio_pessoal"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))

    for ax, column in zip(axes, columns):
        data = train[column].dropna()
        upper = data.quantile(0.99) if len(data) > 0 else np.nan
        plot_data = data[data <= upper] if len(data) > 0 else data
        sns.boxplot(y=plot_data, ax=ax, color="#d99b43")
        ax.set_title(f"{column}\n(visualizacao ate p99)")
        ax.set_ylabel("Valor")

    plt.tight_layout()
    plt.savefig(output, dpi=140)
    plt.close()
    return output


def save_outputs(train: pd.DataFrame, variable_summary: pd.DataFrame) -> list[Path]:
    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    variable_summary.to_csv(GRAFICOS_DIR / "resumo_variaveis.csv", index=False)
    train.describe(include="all").transpose().to_csv(GRAFICOS_DIR / "estatisticas_descritivas.csv")

    return [
        save_target_distribution(train),
        save_missing_values_chart(variable_summary),
        save_numeric_histograms(train),
        save_categorical_counts(train),
        save_financial_boxplots(train),
    ]


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)

    if df.empty:
        return "_Nenhum registro._"

    string_df = df.astype("object").where(pd.notna(df), "")
    headers = [str(column) for column in string_df.columns]
    rows = [[str(value) for value in row] for row in string_df.to_numpy()]

    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]

    return "\n".join([header_line, separator_line, *row_lines])


def write_report(
    train: pd.DataFrame,
    dictionary: pd.DataFrame,
    sample_submission: pd.DataFrame,
    variable_summary: pd.DataFrame,
    validations: dict[str, object],
    charts: list[Path],
) -> None:
    target_counts = train[TARGET].value_counts().sort_index()
    target_pct = pct(train[TARGET].value_counts(normalize=True).sort_index())
    target_table = pd.DataFrame(
        {
            TARGET: target_counts.index,
            "quantidade": target_counts.values,
            "percentual": target_pct.values,
        }
    )

    missing_table = variable_summary[variable_summary["faltantes"] > 0][
        ["variavel", "faltantes", "faltantes_pct", "tipo_sugerido"]
    ].sort_values("faltantes", ascending=False)

    constants = variable_summary[variable_summary["valores_unicos"] <= 1][
        ["variavel", "valores_unicos", "tipo_sugerido"]
    ]

    kind_counts = (
        variable_summary.groupby(["papel", "tipo_sugerido"])
        .size()
        .reset_index(name="quantidade")
        .sort_values(["papel", "tipo_sugerido"])
    )

    numeric_stats = train[list(NUMERIC_QUANTITATIVE & set(train.columns))].describe().transpose()
    numeric_stats = numeric_stats[["count", "mean", "std", "min", "50%", "max"]].round(2)
    numeric_stats = numeric_stats.reset_index().rename(columns={"index": "variavel", "50%": "mediana"})

    chart_links = "\n".join(
        f"- `{chart.relative_to(ROOT).as_posix()}`" for chart in charts
    )

    content = f"""# Fase 1 - Exploracao Inicial dos Dados

## Objetivo

Conhecer a estrutura e a qualidade inicial dos dados antes de qualquer etapa de pre-processamento ou modelagem. Esta fase nao altera a base, nao remove colunas e nao usa o conjunto de teste da competicao.

## Execucao

Script executado:

```bash
python src/fase1_exploracao.py
```

Arquivos lidos:

- `data/conjunto_de_treinamento.csv`
- `data/dicionario_de_dados.xlsx`, aba `Conjunto de Treinamento`
- `data/exemplo_arquivo_respostas.csv`, apenas para validar o formato de submissao

## Validacoes Estruturais

- Shape do treinamento: `{validations["train_shape"][0]}` linhas x `{validations["train_shape"][1]}` colunas.
- Shape do exemplo de respostas: `{validations["sample_submission_shape"][0]}` linhas x `{validations["sample_submission_shape"][1]}` colunas.
- Coluna alvo `{TARGET}` presente: `{validations["target_exists"]}`.
- Coluna de identificacao `{ID_COL}` presente: `{validations["id_exists"]}`.
- IDs duplicados: `{validations["duplicate_ids"]}`.
- Ordem e nomes das colunas batem com o dicionario: `{validations["dictionary_matches_train_columns"]}`.
- Colunas apenas no CSV de treino: `{validations["columns_only_in_train"]}`.
- Colunas apenas no dicionario: `{validations["columns_only_in_dictionary"]}`.
- Colunas do exemplo de respostas: `{validations["sample_submission_columns"]}`.

O treino possui 41 atributos mais a variavel alvo `{TARGET}`.

## Distribuicao da Variavel Alvo

{markdown_table(target_table)}

A base esta perfeitamente balanceada entre bons pagadores e inadimplentes. Um classificador ingenuo que sempre previsse a classe majoritaria teria acuracia de `50.00%`, pois nao ha classe majoritaria.

## Valores Faltantes

{markdown_table(missing_table)}

As colunas com maior concentracao de faltantes estao ligadas ao companheiro do solicitante. Isso provavelmente indica ausencia de companheiro ou informacao nao fornecida, mas a decisao de tratamento fica para a Fase 2.

## Variaveis Constantes

{markdown_table(constants)}

Variaveis constantes nao carregam informacao discriminativa no conjunto de treinamento. Elas devem ser consideradas na Fase 2 ou Fase 3, mas ainda nao foram removidas nesta fase.

## Tipos de Variaveis

{markdown_table(kind_counts)}

A classificacao acima combina o dicionario de dados com o significado das colunas. Algumas variaveis sao numericas no arquivo, mas representam codigos ou categorias, como DDD, profissao, ocupacao, produto solicitado, estado civil e localidade.

## Estatisticas Numericas

{markdown_table(numeric_stats)}

Rendas e patrimonio apresentam valores extremos, entao os graficos usam visualizacao limitada ao percentil 99 apenas para facilitar leitura. Nenhum outlier foi removido ou tratado nesta fase.

## Graficos Gerados

{chart_links}

## Achados Principais

- O arquivo de treinamento foi carregado corretamente com separador `,`.
- O conjunto tem 20.000 registros, 41 atributos e 1 alvo.
- A variavel alvo esta balanceada: 10.000 registros de cada classe.
- Existem 6 colunas com valores faltantes.
- `grau_instrucao` e `possui_telefone_celular` aparecem constantes no treino.
- `id_solicitante` e apenas identificador e nao deve ser usado como atributo preditivo.
- Ha varias colunas numericas que devem ser tratadas como categoricas codificadas.

## Encaminhamentos Para as Proximas Fases

- Fase 2 deve decidir como imputar valores faltantes, especialmente nas variaveis de companheiro, profissao, ocupacao e residencia.
- Fase 2 deve separar variaveis quantitativas de codigos categoricos antes de codificar e normalizar.
- Fase 3 deve avaliar se variaveis constantes, quase constantes ou muito granulares devem ser removidas.
- Fase 3 deve investigar relacoes entre renda, idade, tempo de residencia, emprego e inadimplencia.
"""

    RELATORIO_PATH.write_text(textwrap.dedent(content), encoding="utf-8")


def main() -> None:
    sns.set_theme(style="whitegrid")

    train, dictionary, sample_submission = read_inputs()
    variable_summary = build_variable_summary(train, dictionary)
    validations = validate_inputs(train, dictionary, sample_submission)
    charts = save_outputs(train, variable_summary)
    write_report(train, dictionary, sample_submission, variable_summary, validations, charts)

    print("Fase 1 concluida.")
    print(f"Relatorio: {RELATORIO_PATH.relative_to(ROOT)}")
    print(f"Graficos e tabelas: {GRAFICOS_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
