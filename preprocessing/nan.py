"""
preprocessing/nan.py

Tratamiento de valores faltantes (NaN) en Load_Forecast_API.

Responsabilidad
---------------
Este módulo implementa diferentes estrategias de imputación de valores NaN.

En la configuración actual del proyecto se distinguen dos casos:

    1. Variables energéticas
       -> similar_days

    2. Variables meteorológicas
       -> linear_interpolation

El método similar_days reutiliza la misma lógica implementada para el
tratamiento de ceros:

    valor día anterior, mismo instante
    valor día siguiente, mismo instante
    promedio del día

con pesos configurables alpha y beta.

IMPORTANTE
----------
Este módulo NO realiza:

    - tratamiento de ceros;
    - tratamiento de outliers;
    - resampleo;
    - alineación energía-meteorología;
    - escalado;
    - feature engineering.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from preprocessing.zeros import (
    _calculate_daily_valid_mean,
    _is_valid_reference,
    _weighted_available_mean,
)


# =============================================================================
# EXCEPCIONES
# =============================================================================


class NaNTreatmentError(RuntimeError):
    """
    Error producido durante el tratamiento de valores NaN.
    """

    pass


# =============================================================================
# SIMILAR DAYS
# =============================================================================


def replace_nan_similar_days(
    series: pd.Series,
    *,
    alpha: float,
    beta: float,
) -> pd.Series:
    """
    Reemplaza valores NaN mediante el método similar_days.

    Fórmula
    -------
    Para un instante t:

        x_hat(t) =
            alpha * x(t - 1 día)
            +
            beta * x(t + 1 día)
            +
            gamma * mean(día)

    donde:

        gamma = 1 - alpha - beta

    Si alguna referencia no está disponible, los pesos restantes se
    renormalizan.

    Parameters
    ----------
    series : pandas.Series
        Serie temporal con DatetimeIndex.

    alpha : float
        Peso correspondiente al mismo instante del día anterior.

    beta : float
        Peso correspondiente al mismo instante del día siguiente.

    Returns
    -------
    pandas.Series
        Copia de la serie con los NaN reemplazados cuando existe información
        suficiente.

    Notes
    -----
    Las referencias se obtienen siempre de la serie ORIGINAL.

    Por lo tanto, un valor previamente imputado no se utiliza posteriormente
    para imputar otro valor.

    Esto evita propagación artificial de imputaciones.
    """

    if not isinstance(
        series.index,
        pd.DatetimeIndex,
    ):
        raise NaNTreatmentError(
            "similar_days requiere un DatetimeIndex."
        )

    if not 0 <= alpha <= 1:
        raise NaNTreatmentError(
            "alpha debe estar entre 0 y 1."
        )

    if not 0 <= beta <= 1:
        raise NaNTreatmentError(
            "beta debe estar entre 0 y 1."
        )

    if alpha + beta > 1:
        raise NaNTreatmentError(
            "alpha + beta no puede ser mayor que 1."
        )

    gamma = (
        1.0
        - alpha
        - beta
    )

    # -------------------------------------------------------------------------
    # Copia original
    # -------------------------------------------------------------------------

    original = series.copy()

    result = series.copy()

    # -------------------------------------------------------------------------
    # Promedio diario
    # -------------------------------------------------------------------------
    #
    # Esta función ya ignora NaN y también ceros.
    #
    # Esto es intencional porque, para las variables energéticas,
    # un cero puede representar también un dato inválido.
    #

    daily_means = _calculate_daily_valid_mean(
        original
    )

    # -------------------------------------------------------------------------
    # Localizar NaN
    # -------------------------------------------------------------------------

    nan_timestamps = original.index[
        original.isna()
    ]

    # -------------------------------------------------------------------------
    # Imputación
    # -------------------------------------------------------------------------

    for timestamp in nan_timestamps:

        previous_timestamp = (
            timestamp
            - pd.Timedelta(days=1)
        )

        next_timestamp = (
            timestamp
            + pd.Timedelta(days=1)
        )

        # ---------------------------------------------------------------------
        # Mismo instante del día anterior
        # ---------------------------------------------------------------------

        if previous_timestamp in original.index:

            previous_value = original.loc[
                previous_timestamp
            ]

        else:

            previous_value = np.nan

        # ---------------------------------------------------------------------
        # Mismo instante del día siguiente
        # ---------------------------------------------------------------------

        if next_timestamp in original.index:

            next_value = original.loc[
                next_timestamp
            ]

        else:

            next_value = np.nan

        # ---------------------------------------------------------------------
        # Promedio del día actual
        # ---------------------------------------------------------------------

        daily_mean = daily_means.get(
            timestamp.normalize(),
            np.nan,
        )

        # ---------------------------------------------------------------------
        # Estimación ponderada
        # ---------------------------------------------------------------------

        estimated_value = _weighted_available_mean(
            [
                (
                    previous_value,
                    alpha,
                ),
                (
                    next_value,
                    beta,
                ),
                (
                    daily_mean,
                    gamma,
                ),
            ]
        )

        if pd.notna(
            estimated_value
        ):

            result.loc[
                timestamp
            ] = estimated_value

    return result


# =============================================================================
# PROMEDIO DIARIO
# =============================================================================


def replace_nan_daily_mean(
    series: pd.Series,
) -> pd.Series:
    """
    Reemplaza NaN por el promedio válido del mismo día.

    Los ceros también son ignorados al calcular el promedio diario.
    """

    result = series.copy()

    daily_means = _calculate_daily_valid_mean(
        series
    )

    nan_timestamps = series.index[
        series.isna()
    ]

    for timestamp in nan_timestamps:

        daily_mean = daily_means.get(
            timestamp.normalize(),
            np.nan,
        )

        if _is_valid_reference(
            daily_mean
        ):

            result.loc[
                timestamp
            ] = daily_mean

    return result


# =============================================================================
# INTERPOLACIÓN LINEAL TEMPORAL
# =============================================================================


def replace_nan_linear_interpolation(
    series: pd.Series,
) -> pd.Series:
    """
    Interpola temporalmente los valores NaN.

    Se utiliza:

        interpolate(
            method="time",
            limit_area="inside"
        )

    limit_area="inside" es importante porque evita extrapolar valores fuera
    del rango observado.

    Ejemplo
    -------

        10:00 -> 20
        11:00 -> NaN
        12:00 -> 24

    produce:

        11:00 -> 22

    pero:

        10:00 -> NaN
        11:00 -> 20

    mantiene el primer NaN porque no existe información a ambos lados.
    """

    if not isinstance(
        series.index,
        pd.DatetimeIndex,
    ):
        raise NaNTreatmentError(
            "linear_interpolation requiere un DatetimeIndex."
        )

    return series.interpolate(
        method="time",
        limit_area="inside",
    )


# =============================================================================
# SELECTOR DE MÉTODO
# =============================================================================


def replace_nan_in_series(
    series: pd.Series,
    *,
    method: str,
    alpha: float = 0.5,
    beta: float = 0.3,
) -> pd.Series:
    """
    Aplica el método seleccionado para tratamiento de NaN.

    Métodos soportados
    ------------------
    similar_days
        Promedio ponderado utilizando días vecinos.

    daily_mean
        Promedio del mismo día.

    linear_interpolation
        Interpolación temporal.

    forward_fill
        Último valor válido anterior.

    backward_fill
        Primer valor válido posterior.

    none
        No modifica los NaN.
    """

    method = (
        method
        .strip()
        .lower()
    )

    if method == "none":

        return series.copy()

    if method == "similar_days":

        return replace_nan_similar_days(
            series,
            alpha=alpha,
            beta=beta,
        )

    if method == "daily_mean":

        return replace_nan_daily_mean(
            series
        )

    if method == "linear_interpolation":

        return replace_nan_linear_interpolation(
            series
        )

    if method == "forward_fill":

        return series.ffill()

    if method == "backward_fill":

        return series.bfill()

    raise NaNTreatmentError(
        f"Método de tratamiento de NaN no soportado: {method!r}"
    )


# =============================================================================
# DATAFRAME
# =============================================================================


def replace_nan_in_dataframe(
    df: pd.DataFrame,
    *,
    columns: Iterable[str],
    method: str,
    alpha: float = 0.5,
    beta: float = 0.3,
) -> pd.DataFrame:
    """
    Aplica el tratamiento de NaN a varias columnas.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset original.

    columns : Iterable[str]
        Columnas que deben procesarse.

    method : str
        Método de imputación.

    alpha : float
        Peso del día anterior para similar_days.

    beta : float
        Peso del día siguiente para similar_days.

    Returns
    -------
    pandas.DataFrame
        Copia del DataFrame con los NaN tratados.
    """

    result = df.copy()

    for column in columns:

        if column not in result.columns:

            continue

        nan_before = int(
            result[column]
            .isna()
            .sum()
        )

        result[column] = replace_nan_in_series(
            result[column],
            method=method,
            alpha=alpha,
            beta=beta,
        )

        nan_after = int(
            result[column]
            .isna()
            .sum()
        )

        corrected = (
            nan_before
            - nan_after
        )

        print(
            f"  {column}: "
            f"{nan_before} NaN -> "
            f"{corrected} corregidos -> "
            f"{nan_after} restantes"
        )

    return result