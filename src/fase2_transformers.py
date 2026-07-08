from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def to_string_array(X):
    return np.asarray(X).astype(str)


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    log_columns: tuple[str, ...]
    outlier_columns: tuple[str, ...]
    outlier_quantile: float = 0.99


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create deterministic features learned only from the fit dataset."""

    def __init__(self, config: FeatureEngineeringConfig):
        self.config = config

    def fit(self, X: pd.DataFrame, y=None):
        self.outlier_thresholds_ = {}

        for column in self.config.outlier_columns:
            if column in X.columns:
                numeric = pd.to_numeric(X[column], errors="coerce")
                self.outlier_thresholds_[column] = float(
                    numeric.quantile(self.config.outlier_quantile)
                )

        self.feature_names_in_ = list(X.columns)
        self.feature_names_out_ = self._output_columns(self.feature_names_in_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()

        for column in self.config.log_columns:
            if column in X_out.columns:
                numeric = pd.to_numeric(X_out[column], errors="coerce")
                X_out[f"{column}_log1p"] = np.log1p(numeric.clip(lower=0))

        for column, threshold in self.outlier_thresholds_.items():
            if column in X_out.columns:
                numeric = pd.to_numeric(X_out[column], errors="coerce")
                X_out[f"{column}_acima_p99"] = (numeric > threshold).astype("int8")

        return X_out

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray(self.feature_names_out_, dtype=object)
        return np.asarray(self._output_columns(list(input_features)), dtype=object)

    def _output_columns(self, input_columns: list[str]) -> list[str]:
        columns = list(input_columns)

        for column in self.config.log_columns:
            if column in input_columns:
                columns.append(f"{column}_log1p")

        for column in self.config.outlier_columns:
            if column in input_columns:
                columns.append(f"{column}_acima_p99")

        return columns


class EthicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create lower-risk features used by the Fase 2.1 balanced pipeline."""

    AGE_LABELS = ["<18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    AGE_BINS = [-np.inf, 17, 24, 34, 44, 54, 64, np.inf]
    UF_TO_REGION = {
        "AC": "Norte",
        "AP": "Norte",
        "AM": "Norte",
        "PA": "Norte",
        "RO": "Norte",
        "RR": "Norte",
        "TO": "Norte",
        "AL": "Nordeste",
        "BA": "Nordeste",
        "CE": "Nordeste",
        "MA": "Nordeste",
        "PB": "Nordeste",
        "PE": "Nordeste",
        "PI": "Nordeste",
        "RN": "Nordeste",
        "SE": "Nordeste",
        "DF": "Centro-Oeste",
        "GO": "Centro-Oeste",
        "MT": "Centro-Oeste",
        "MS": "Centro-Oeste",
        "ES": "Sudeste",
        "MG": "Sudeste",
        "RJ": "Sudeste",
        "SP": "Sudeste",
        "PR": "Sul",
        "RS": "Sul",
        "SC": "Sul",
    }

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = list(X.columns)
        self.feature_names_out_ = self._output_columns(self.feature_names_in_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()

        if "idade" in X_out.columns:
            idade = pd.to_numeric(X_out["idade"], errors="coerce")
            X_out["faixa_etaria"] = pd.cut(
                idade,
                bins=self.AGE_BINS,
                labels=self.AGE_LABELS,
                right=True,
                include_lowest=True,
            ).astype("object")
            X_out["faixa_etaria"] = X_out["faixa_etaria"].where(
                X_out["faixa_etaria"].notna(), "MISSING"
            )

        if "estado_onde_reside" in X_out.columns:
            reside = self._clean_uf(X_out["estado_onde_reside"])
            X_out["regiao_reside"] = reside.map(self.UF_TO_REGION).fillna("MISSING")
        else:
            reside = pd.Series([""] * len(X_out), index=X_out.index)

        if {"estado_onde_nasceu", "estado_onde_reside"}.issubset(X_out.columns):
            nasceu = self._clean_uf(X_out["estado_onde_nasceu"])
            X_out["mora_onde_nasceu"] = np.where(
                (nasceu != "") & (reside != "") & (nasceu == reside),
                "sim",
                "nao",
            )

        if {"estado_onde_trabalha", "estado_onde_reside"}.issubset(X_out.columns):
            trabalha = self._clean_uf(X_out["estado_onde_trabalha"])
            X_out["trabalha_onde_reside"] = np.where(
                trabalha == "",
                "sem_info",
                np.where(trabalha == reside, "sim", "nao"),
            )

        return X_out

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray(self.feature_names_out_, dtype=object)
        return np.asarray(self._output_columns(list(input_features)), dtype=object)

    def _output_columns(self, input_columns: list[str]) -> list[str]:
        columns = list(input_columns)
        derived = [
            "faixa_etaria",
            "regiao_reside",
            "mora_onde_nasceu",
            "trabalha_onde_reside",
        ]
        for column in derived:
            if column not in columns:
                columns.append(column)
        return columns

    @staticmethod
    def _clean_uf(series: pd.Series) -> pd.Series:
        return series.fillna("").astype(str).str.strip().str.upper()


class PerformanceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create performance-first features used by the Fase 2.2 pipeline."""

    AGE_LABELS = ["<18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    AGE_BINS = [-np.inf, 17, 24, 34, 44, 54, 64, np.inf]

    DERIVED_COLUMNS = [
        "renda_total",
        "renda_por_dependente",
        "tem_renda_extra",
        "renda_extra_pct",
        "tem_patrimonio",
        "patrimonio_por_renda",
        "renda_por_idade",
        "idade_clipped",
        "faixa_idade",
        "tel_residencial_bin",
        "tel_trabalho_bin",
        "email_bin",
        "sem_telefone",
        "score_contato",
        "local_residencia_trabalho_igual",
        "trabalha_onde_reside",
        "mora_onde_nasceu",
        "qtde_tipos_cartao",
        "tem_algum_cartao",
        "contas_total",
        "tem_conta_bancaria",
        "tem_conta_especial",
        "tempo_residencia_por_idade",
        "sem_info_profissional",
        "sem_info_companheiro",
        "sem_info_residencia",
    ]

    def fit(self, X: pd.DataFrame, y=None):
        idade = self._numeric(X, "idade")
        median = idade.clip(lower=18, upper=90).median()
        self.idade_clipped_median_ = float(median) if pd.notna(median) else 35.0
        self.feature_names_in_ = list(X.columns)
        self.feature_names_out_ = self._output_columns(self.feature_names_in_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()

        renda_regular = self._numeric(X_out, "renda_mensal_regular")
        renda_extra = self._numeric(X_out, "renda_extra")
        dependentes = self._numeric(X_out, "qtde_dependentes")
        idade = self._numeric(X_out, "idade")
        patrimonio = self._numeric(X_out, "valor_patrimonio_pessoal")
        meses_residencia = self._numeric(X_out, "meses_na_residencia")
        contas = self._numeric(X_out, "qtde_contas_bancarias")
        contas_especiais = self._numeric(X_out, "qtde_contas_bancarias_especiais")

        renda_total = renda_regular.fillna(0) + renda_extra.fillna(0)
        idade_clipped = idade.clip(lower=18, upper=90)

        X_out["renda_total"] = renda_total
        X_out["renda_por_dependente"] = renda_total / (dependentes.fillna(0) + 1)
        X_out["tem_renda_extra"] = (renda_extra.fillna(0) > 0).astype("int8")
        X_out["renda_extra_pct"] = renda_extra.fillna(0) / (renda_total + 1)
        X_out["tem_patrimonio"] = (patrimonio.fillna(0) > 0).astype("int8")
        X_out["patrimonio_por_renda"] = patrimonio.fillna(0) / (renda_total + 1)
        idade_safe = idade_clipped.fillna(self.idade_clipped_median_)
        X_out["renda_por_idade"] = renda_total / (idade_safe + 1)
        X_out["idade_clipped"] = idade_clipped
        X_out["faixa_idade"] = pd.cut(
            idade,
            bins=self.AGE_BINS,
            labels=self.AGE_LABELS,
            right=True,
            include_lowest=True,
        ).astype("object")
        X_out["faixa_idade"] = X_out["faixa_idade"].where(
            X_out["faixa_idade"].notna(), "MISSING"
        )

        tel_residencial = self._yes_no(X_out, "possui_telefone_residencial")
        tel_trabalho = self._yes_no(X_out, "possui_telefone_trabalho")
        email = self._binary(X_out, "possui_email")
        X_out["tel_residencial_bin"] = tel_residencial
        X_out["tel_trabalho_bin"] = tel_trabalho
        X_out["email_bin"] = email
        X_out["sem_telefone"] = ((tel_residencial == 0) & (tel_trabalho == 0)).astype("int8")
        X_out["score_contato"] = tel_residencial + tel_trabalho + email

        X_out["local_residencia_trabalho_igual"] = self._same_non_missing(
            X_out, "local_onde_reside", "local_onde_trabalha"
        )
        X_out["trabalha_onde_reside"] = self._same_non_missing(
            X_out, "estado_onde_reside", "estado_onde_trabalha"
        )
        X_out["mora_onde_nasceu"] = self._same_non_missing(
            X_out, "estado_onde_reside", "estado_onde_nasceu"
        )

        card_columns = [
            "possui_cartao_visa",
            "possui_cartao_mastercard",
            "possui_cartao_diners",
            "possui_cartao_amex",
            "possui_outros_cartoes",
        ]
        card_matrix = [self._binary(X_out, column) for column in card_columns]
        qtde_tipos_cartao = sum(card_matrix)
        X_out["qtde_tipos_cartao"] = qtde_tipos_cartao
        X_out["tem_algum_cartao"] = (qtde_tipos_cartao > 0).astype("int8")

        contas_total = contas.fillna(0) + contas_especiais.fillna(0)
        X_out["contas_total"] = contas_total
        X_out["tem_conta_bancaria"] = (contas.fillna(0) > 0).astype("int8")
        X_out["tem_conta_especial"] = (contas_especiais.fillna(0) > 0).astype("int8")
        X_out["tempo_residencia_por_idade"] = meses_residencia.fillna(0) / (idade_safe + 1)

        X_out["sem_info_profissional"] = (
            X_out[["profissao", "ocupacao"]].isna().any(axis=1)
            if {"profissao", "ocupacao"}.issubset(X_out.columns)
            else 0
        )
        X_out["sem_info_companheiro"] = (
            X_out[["profissao_companheiro", "grau_instrucao_companheiro"]].isna().all(axis=1)
            if {"profissao_companheiro", "grau_instrucao_companheiro"}.issubset(X_out.columns)
            else 0
        )
        X_out["sem_info_residencia"] = (
            X_out[["tipo_residencia", "meses_na_residencia"]].isna().any(axis=1)
            if {"tipo_residencia", "meses_na_residencia"}.issubset(X_out.columns)
            else 0
        )

        for column in [
            "sem_info_profissional",
            "sem_info_companheiro",
            "sem_info_residencia",
        ]:
            X_out[column] = X_out[column].astype("int8")

        return X_out

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray(self.feature_names_out_, dtype=object)
        return np.asarray(self._output_columns(list(input_features)), dtype=object)

    def _output_columns(self, input_columns: list[str]) -> list[str]:
        columns = list(input_columns)
        for column in self.DERIVED_COLUMNS:
            if column not in columns:
                columns.append(column)
        return columns

    @staticmethod
    def _numeric(X: pd.DataFrame, column: str) -> pd.Series:
        if column not in X.columns:
            return pd.Series(np.nan, index=X.index, dtype="float64")
        return pd.to_numeric(X[column], errors="coerce")

    @staticmethod
    def _binary(X: pd.DataFrame, column: str) -> pd.Series:
        if column not in X.columns:
            return pd.Series(0, index=X.index, dtype="int8")
        return pd.to_numeric(X[column], errors="coerce").fillna(0).astype("int8")

    @staticmethod
    def _yes_no(X: pd.DataFrame, column: str) -> pd.Series:
        if column not in X.columns:
            return pd.Series(0, index=X.index, dtype="int8")
        clean = X[column].fillna("").astype(str).str.strip().str.upper()
        return (clean == "Y").astype("int8")

    @staticmethod
    def _same_non_missing(X: pd.DataFrame, left: str, right: str) -> pd.Series:
        if not {left, right}.issubset(X.columns):
            return pd.Series("sem_info", index=X.index, dtype="object")
        left_clean = X[left].fillna("").astype(str).str.strip().str.upper()
        right_clean = X[right].fillna("").astype(str).str.strip().str.upper()
        return pd.Series(
            np.where(
                (left_clean == "") | (right_clean == ""),
                "sem_info",
                np.where(left_clean == right_clean, "sim", "nao"),
            ),
            index=X.index,
            dtype="object",
        )
