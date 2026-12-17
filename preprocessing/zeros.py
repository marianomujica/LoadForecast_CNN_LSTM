"""
preprocessing/zeros.py

Tratamiento de valores cero en Load_Forecast_API.

El método principal implementado actualmente es:

    similar_days

Está diseñado especialmente para variables eléctricas, donde un valor cero
puede representar un dato inválido o faltante en lugar de una demanda
eléctrica realmente nula.

IMPORTANTE
----------
Este módulo solamente modifica valores exactamente iguales a cero.

Los NaN se procesan posteriormente en:

    preprocessing/nan.py

aunque podrán utilizar la misma lógica "similar_days".
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


# =============================================================================
# EXCEPCIONES
# =============================================================================


class ZeroTreatmentError(RuntimeError):
    """
    Error producido durante el tratamiento de valores cero.
    """

    pass


# =============================================================================
# UTILIDADES
# =============================================================================


def _is_valid_reference(
    value: float,
) -> bool:
    """
    Determina si un valor puede utilizarse como referencia para imputación.

    Un valor válido debe:

        - no ser NaN;
        - ser finito;
        - ser distinto de cero.

    Esto evita utilizar otro dato inválido para corregir el dato actual.
    """

    return (
        pd.notna(value)
        and np.isfinite(value)
        and value != 0
    )


def _weighted_available_mean(
    values_and_weights: list[
        tuple[float, float]
    ],
) -> float:
    """
    Calcula un promedio ponderado utilizando únicamente referencias válidas.

    Si alguna referencia no está disponible, su peso se elimina y los pesos
    restantes se renormalizan automáticamente.

    Ejemplo
    -------
    Pesos originales:

        anterior = 0.5
        siguiente = 0.3
        promedio = 0.2

    Si no existe el valor siguiente:

        anterior = 0.5
        promedio = 0.2

    se calcula:

        (0.5 * anterior + 0.2 * promedio) / (0.5 + 0.2)

    Returns
    -------
    float
        Valor estimado.

        Devuelve NaN si no existe ninguna referencia válida.
    """

    valid_pairs = [
        (value, weight)
        for value, weight in values_and_weights
        if (
            _is_valid_reference(value)
            and weight > 0
        )
    ]

    if not valid_pairs:
        return np.nan

    weight_sum = sum(
        weight
        for _, weight in valid_pairs
    )

    if weight_sum <= 0:
        return np.nan

    return sum(
        value * weight
        for value, weight in valid_pairs
    ) / weight_sum


# =============================================================================
# PROMEDIOS DIARIOS
# =============================================================================


def _calculate_daily_valid_mean(
    series: pd.Series,
) -> pd.Series:
    """
    Calcula el promedio diario ignorando ceros y NaN.

    Parameters
    ----------
    series : pandas.Series
        Serie con DatetimeIndex.

    Returns
    -------
    pandas.Series
        Serie cuyo índice es la fecha normalizada del día y cuyo valor es
        el promedio de observaciones válidas de ese día.
    """

    valid_series = series.copy()

    # Los ceros son considerados inválidos para este método.
    valid_series = valid_series.replace(
        0,
        np.nan,
    )

    # Agrupar por día calendario.
    daily_mean = valid_series.groupby(
        valid_series.index.normalize()
    ).mean()

    return daily_mean


# =============================================================================
# MÉTODO SIMILAR DAYS
# =============================================================================


def replace_zeros_similar_days(
    series: pd.Series,
    *,
    alpha: float,
    beta: float,
) -> pd.Series:
    """
    Reemplaza valores cero mediante el método similar_days.

    Fórmula base
    ------------
    Para un instante t:

        x_hat(t) =
            alpha * x(t - 1 día)
            +
            beta * x(t + 1 día)
            +
            gamma * mean(día)

    donde:

        gamma = 1 - alpha - beta

    Si alguna referencia no existe o es inválida, los pesos restantes se
    renormalizan.

    Parameters
    ----------
    series : pandas.Series
        Serie temporal energética.

    alpha : float
        Peso del mismo instante del día anterior.

    beta : float
        Peso del mismo instante del día siguiente.

    Returns
    -------
    pandas.Series
        Copia de la serie con los ceros reemplazados cuando fue posible.

    Important
    ---------
    El cálculo utiliza una COPIA ORIGINAL de la serie como referencia.

    Esto significa que los valores imputados anteriormente no son utilizados
    para imputar los siguientes.

    De esta manera evitamos una propagación artificial de imputaciones.
    """

    if not isinstance(
        series.index,
        pd.DatetimeIndex,
    ):
        raise ZeroTreatmentError(
            "similar_days requiere un DatetimeIndex."
        )

    if not 0 <= alpha <= 1:
        raise ZeroTreatmentError(
            "alpha debe estar entre 0 y 1."
        )

    if not 0 <= beta <= 1:
        raise ZeroTreatmentError(
            "beta debe estar entre 0 y 1."
        )

    if alpha + beta > 1:
        raise ZeroTreatmentError(
            "alpha + beta no puede ser mayor que 1."
        )

    gamma = (
        1.0
        - alpha
        - beta
    )

    # -------------------------------------------------------------------------
    # Serie original
    # -------------------------------------------------------------------------
    #
    # Las referencias siempre salen de esta copia.
    #

    original = series.copy()

    result = series.copy()

    # -------------------------------------------------------------------------
    # Promedios diarios
    # -------------------------------------------------------------------------

    daily_means = _calculate_daily_valid_mean(
        original
    )

    # -------------------------------------------------------------------------
    # Localizar ceros
    # -------------------------------------------------------------------------

    zero_mask = (
        original == 0
    )

    zero_timestamps = (
        original.index[zero_mask]
    )

    # -------------------------------------------------------------------------
    # Imputación
    # -------------------------------------------------------------------------

    for timestamp in zero_timestamps:

        previous_timestamp = (
            timestamp
            - pd.Timedelta(days=1)
        )

        next_timestamp = (
            timestamp
            + pd.Timedelta(days=1)
        )

        # ---------------------------------------------------------------------
        # Día anterior
        # ---------------------------------------------------------------------

        if previous_timestamp in original.index:

            previous_value = original.loc[
                previous_timestamp
            ]

        else:

            previous_value = np.nan

        # ---------------------------------------------------------------------
        # Día siguiente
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

        normalized_day = (
            timestamp.normalize()
        )

        daily_mean = daily_means.get(
            normalized_day,
            np.nan,
        )

        # ---------------------------------------------------------------------
        # Promedio ponderado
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
# MÉTODOS ALTERNATIVOS
# =============================================================================


def replace_zeros_daily_mean(
    series: pd.Series,
) -> pd.Series:
    """
    Reemplaza ceros por el promedio válido del mismo día.

    Este método queda disponible como alternativa configurable.
    """

    result = series.copy()

    daily_means = _calculate_daily_valid_mean(
        series
    )

    zero_timestamps = series.index[
        series == 0
    ]

    for timestamp in zero_timestamps:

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
# SELECTOR DE MÉTODO
# =============================================================================


def replace_zeros_in_series(
    series: pd.Series,
    *,
    method: str,
    alpha: float = 0.5,
    beta: float = 0.3,
) -> pd.Series:
    """
    Aplica el método de tratamiento de ceros seleccionado.

    Métodos soportados
    ------------------
    similar_days
        Método ponderado basado en días vecinos.

    daily_mean
        Promedio del mismo día.

    forward_fill
        Último valor válido anterior.

    backward_fill
        Primer valor válido posterior.

    linear_interpolation
        Interpolación lineal temporal.

    none
        No modifica los ceros.
    """

    method = (
        method
        .strip()
        .lower()
    )

    if method == "none":

        return series.copy()

    if method == "similar_days":

        return replace_zeros_similar_days(
            series,
            alpha=alpha,
            beta=beta,
        )

    if method == "daily_mean":

        return replace_zeros_daily_mean(
            series
        )

    # Para los métodos siguientes primero transformamos
    # los ceros en NaN temporales.

    working = series.replace(
        0,
        np.nan,
    )

    if method == "forward_fill":

        return working.ffill()

    if method == "backward_fill":

        return working.bfill()

    if method == "linear_interpolation":

        if not isinstance(
            working.index,
            pd.DatetimeIndex,
        ):
            raise ZeroTreatmentError(
                "linear_interpolation requiere un DatetimeIndex."
            )

        return working.interpolate(
            method="time"
        )

    raise ZeroTreatmentError(
        f"Método de tratamiento de ceros no soportado: {method!r}"
    )


# =============================================================================
# DATAFRAME
# =============================================================================


def replace_zeros_in_dataframe(
    df: pd.DataFrame,
    *,
    columns: Iterable[str],
    method: str,
    alpha: float = 0.5,
    beta: float = 0.3,
) -> pd.DataFrame:
    """
    Aplica el tratamiento de ceros a varias columnas de un DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset.

    columns : Iterable[str]
        Columnas sobre las que se aplicará el tratamiento.

    method : str
        Método seleccionado.

    alpha, beta : float
        Pesos utilizados por similar_days.

    Returns
    -------
    pandas.DataFrame
        Copia del DataFrame tratado.
    """

    result = df.copy()

    for column in columns:

        if column not in result.columns:

            continue

        zeros_before = int(
            (result[column] == 0).sum()
        )

        result[column] = replace_zeros_in_series(
            result[column],
            method=method,
            alpha=alpha,
            beta=beta,
        )

        zeros_after = int(
            (result[column] == 0).sum()
        )

        corrected = (
            zeros_before
            - zeros_after
        )

        print(
            f"  {column}: "
            f"{zeros_before} ceros -> "
            f"{corrected} corregidos -> "
            f"{zeros_after} restantes"
        )

    return result