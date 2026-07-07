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
