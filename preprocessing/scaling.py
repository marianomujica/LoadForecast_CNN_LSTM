"""
preprocessing/scaling.py

Escalado de variables para Load_Forecast_API.

Responsabilidad
---------------
Este módulo implementa el escalado de variables numéricas.

Métodos soportados actualmente:

    standard
    minmax
    robust
    none

Principio fundamental
---------------------
Los scalers se AJUSTAN exclusivamente con TRAIN:

    scaler.fit(X_train)

y posteriormente se reutilizan:

    scaler.transform(X_train)
    scaler.transform(X_validation)
    scaler.transform(X_test)
    scaler.transform(X_forecast)

Nunca se debe ejecutar fit() utilizando validation, test o forecast.

Esto evita data leakage.

Separación X / y
----------------
El pipeline mantiene scalers independientes para:

    X -> variables de entrada
    y -> variable objetivo

Esto permite invertir posteriormente el escalado del target:

    y_pred_scaled
        ↓
    inverse_transform
        ↓
    y_pred en unidades originales
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sklearn.base import TransformerMixin
from sklearn.preprocessing import (
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)


# =============================================================================
# EXCEPCIONES
# =============================================================================


class ScalingError(RuntimeError):
    """
    Error relacionado con el escalado de variables.
    """

    pass


# =============================================================================
# CONTENEDOR
# =============================================================================


@dataclass
class FittedScaler:
    """
    Contenedor para un scaler ya ajustado.

    Attributes
    ----------
    scaler
        Objeto scaler de scikit-learn.

        Será None cuando:

            method = "none"

    method
        Método utilizado.

    columns
        Columnas con las cuales fue ajustado.

    fitted
        Indica si el scaler fue ajustado.
    """

    scaler: TransformerMixin | None

    method: str

    columns: list[str]

    fitted: bool = False


# =============================================================================
# FACTORY
# =============================================================================


def create_scaler(
    method: str,
) -> TransformerMixin | None:
    """
    Construye el scaler correspondiente.

    Parameters
    ----------
    method : str
        Método solicitado.

    Returns
    -------
    scaler o None

    Métodos
    -------
    standard
        StandardScaler:

            z = (x - mean) / std

    minmax
        MinMaxScaler:

            x_scaled =
                (x - xmin) / (xmax - xmin)

    robust
        RobustScaler basado en mediana e IQR.

    none
        No realiza escalado.
    """

    method = (
        method
        .strip()
        .lower()
    )

    if method == "standard":

        return StandardScaler()

    if method == "minmax":

        return MinMaxScaler()

    if method == "robust":

        return RobustScaler()

    if method == "none":

        return None

    raise ScalingError(
        f"Método de escalado no soportado: {method!r}"
    )


# =============================================================================
# FIT
# =============================================================================


def fit_dataframe_scaler(
    train_df: pd.DataFrame,
    *,
    columns: list[str],
    method: str,
) -> FittedScaler:
    """
    Ajusta un scaler utilizando exclusivamente TRAIN.

    Parameters
    ----------
    train_df : pandas.DataFrame
        Datos correspondientes al conjunto de entrenamiento.

    columns : list[str]
        Variables que deben escalarse.

    method : str
        Método de escalado.

    Returns
    -------
    FittedScaler
        Scaler ajustado y metadata asociada.

    Raises
    ------
    ScalingError
        Si faltan columnas o existen NaN/infinito.

    Important
    ---------
    Esta función debe recibir únicamente TRAIN.

    No debe recibir:

        train + validation
        train + test
        dataset completo
    """

    if not columns:

        raise ScalingError(
            "No se especificaron columnas para ajustar el scaler."
        )

    missing_columns = [
        column
        for column in columns
        if column not in train_df.columns
    ]

    if missing_columns:

        raise ScalingError(
            "No se pueden escalar columnas inexistentes: "
            f"{missing_columns}"
        )

    values = train_df[
        columns
    ].to_numpy(
        dtype=float
    )

    # -------------------------------------------------------------------------
    # NaN / infinito
    # -------------------------------------------------------------------------
    #
    # Preferimos fallar explícitamente en lugar de permitir que un problema
    # de preprocessing llegue silenciosamente al modelo.
    #

    if np.isnan(values).any():

        raise ScalingError(
            "TRAIN contiene NaN en las variables que se intentan escalar. "
            "Los valores faltantes deben resolverse antes del scaling."
        )

    if not np.isfinite(values).all():

        raise ScalingError(
            "TRAIN contiene valores infinitos en las variables "
            "que se intentan escalar."
        )

    normalized_method = (
        method
        .strip()
        .lower()
    )

    scaler = create_scaler(
        normalized_method
    )

    # -------------------------------------------------------------------------
    # Sin escalado
    # -------------------------------------------------------------------------

    if scaler is None:

        return FittedScaler(
            scaler=None,
            method="none",
            columns=list(columns),
            fitted=True,
        )

    # -------------------------------------------------------------------------
    # FIT SOLO TRAIN
    # -------------------------------------------------------------------------

    scaler.fit(
        values
    )

    return FittedScaler(
        scaler=scaler,
        method=normalized_method,
        columns=list(columns),
        fitted=True,
    )


# =============================================================================
# TRANSFORM
# =============================================================================


def transform_dataframe(
    df: pd.DataFrame,
    fitted_scaler: FittedScaler,
) -> pd.DataFrame:
    """
    Aplica un scaler previamente ajustado.

    NO ejecuta fit().

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset a transformar.

    fitted_scaler : FittedScaler
        Scaler previamente ajustado con TRAIN.

    Returns
    -------
    pandas.DataFrame
        Copia del DataFrame con las columnas escaladas.
    """

    if not fitted_scaler.fitted:

        raise ScalingError(
            "El scaler todavía no fue ajustado."
        )

    result = df.copy()

    columns = fitted_scaler.columns

    missing_columns = [
        column
        for column in columns
        if column not in result.columns
    ]

    if missing_columns:

        raise ScalingError(
            "El DataFrame no contiene las columnas esperadas "
            f"por el scaler: {missing_columns}"
        )

    # -------------------------------------------------------------------------
    # method = none
    # -------------------------------------------------------------------------

    if fitted_scaler.scaler is None:

        return result

    values = result[
        columns
    ].to_numpy(
        dtype=float
    )

    if np.isnan(values).any():

        raise ScalingError(
            "El DataFrame contiene NaN en las variables a transformar."
        )

    if not np.isfinite(values).all():

        raise ScalingError(
            "El DataFrame contiene valores infinitos."
        )

    transformed = (
        fitted_scaler
        .scaler
        .transform(values)
    )

    result.loc[
        :,
        columns
    ] = transformed

    return result


# =============================================================================
# INVERSE TRANSFORM
# =============================================================================


def inverse_transform_dataframe(
    df: pd.DataFrame,
    fitted_scaler: FittedScaler,
) -> pd.DataFrame:
    """
    Invierte el escalado de las columnas correspondientes.

    Resulta útil principalmente para recuperar predicciones en las unidades
    físicas originales.
    """

    if not fitted_scaler.fitted:

        raise ScalingError(
            "El scaler todavía no fue ajustado."
        )

    result = df.copy()

    columns = fitted_scaler.columns

    missing_columns = [
        column
        for column in columns
        if column not in result.columns
    ]

    if missing_columns:

        raise ScalingError(
            "Faltan columnas necesarias para inverse_transform: "
            f"{missing_columns}"
        )

    if fitted_scaler.scaler is None:

        return result

    values = result[
        columns
    ].to_numpy(
        dtype=float
    )

    restored = (
        fitted_scaler
        .scaler
        .inverse_transform(values)
    )

    result.loc[
        :,
        columns
    ] = restored

    return result


# =============================================================================
# TARGET
# =============================================================================


def fit_target_scaler(
    y_train: pd.Series,
    *,
    method: str,
) -> FittedScaler:
    """
    Ajusta un scaler exclusivamente para la variable objetivo.

    El target se convierte temporalmente a DataFrame porque los scalers de
    scikit-learn trabajan naturalmente con matrices 2D.
    """

    if y_train.name is None:

        target_name = "target"

    else:

        target_name = str(
            y_train.name
        )

    target_df = y_train.to_frame(
        name=target_name
    )

    return fit_dataframe_scaler(
        target_df,
        columns=[target_name],
        method=method,
    )


def transform_target(
    y: pd.Series,
    fitted_scaler: FittedScaler,
) -> pd.Series:
    """
    Escala una serie target utilizando un scaler previamente ajustado.
    """

    target_name = (
        fitted_scaler.columns[0]
    )

    target_df = y.to_frame(
        name=target_name
    )

    transformed_df = transform_dataframe(
        target_df,
        fitted_scaler,
    )

    result = transformed_df[
        target_name
    ]

    result.name = y.name

    return result


def inverse_transform_target(
    values: Any,
    fitted_scaler: FittedScaler,
) -> np.ndarray:
    """
    Devuelve valores del target a sus unidades originales.

    Parameters
    ----------
    values
        Puede ser:

            Series
            array 1D
            array 2D

    fitted_scaler
        Scaler del target ajustado con TRAIN.

    Returns
    -------
    numpy.ndarray
        Array con las mismas dimensiones lógicas que la entrada.

    Esta función será especialmente útil para las predicciones del
    CNN-LSTM, que normalmente tendrán dimensiones:

        (n_samples, horizon)

    Ejemplo:

        (200, 96)

    para 200 ventanas con horizonte de 96 pasos.
    """

    array = np.asarray(
        values,
        dtype=float,
    )

    original_shape = (
        array.shape
    )

    # -------------------------------------------------------------------------
    # Sin escalado
    # -------------------------------------------------------------------------

    if fitted_scaler.scaler is None:

        return array.copy()

    if not fitted_scaler.fitted:

        raise ScalingError(
            "El scaler del target todavía no fue ajustado."
        )

    # -------------------------------------------------------------------------
    # El scaler del target fue ajustado sobre una única columna.
    #
    # Por eso convertimos temporalmente cualquier tensor de predicciones
    # a:
    #
    #     (N, 1)
    #
    # aplicamos inverse_transform y restauramos la forma original.
    # -------------------------------------------------------------------------

    flat = array.reshape(
        -1,
        1,
    )

    restored = (
        fitted_scaler
        .scaler
        .inverse_transform(flat)
    )

    return restored.reshape(
        original_shape
    )


# =============================================================================
# FUNCIÓN DE ALTO NIVEL
# =============================================================================


def fit_and_transform_splits(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    columns: list[str],
    method: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    FittedScaler,
]:
    """
    Ajusta el scaler con TRAIN y transforma los tres splits.

    Flujo
    -----

        TRAIN
          │
          └── fit()
                 │
                 ▼
              scaler
             /   |   \\
            /    |    \\
           ▼     ▼     ▼
        TRAIN   VAL   TEST
       transform transform transform

    Returns
    -------
    tuple
        (
            train_scaled,
            validation_scaled,
            test_scaled,
            fitted_scaler
        )
    """

    fitted_scaler = fit_dataframe_scaler(
        train_df,
        columns=columns,
        method=method,
    )

    train_scaled = transform_dataframe(
        train_df,
        fitted_scaler,
    )

    validation_scaled = transform_dataframe(
        validation_df,
        fitted_scaler,
    )

    test_scaled = transform_dataframe(
        test_df,
        fitted_scaler,
    )

    return (
        train_scaled,
        validation_scaled,
        test_scaled,
        fitted_scaler,
    )