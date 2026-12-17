"""
features/temporal.py

Generación de variables temporales para Load_Forecast_API.

Responsabilidad
---------------
Este módulo genera variables temporales a partir del DatetimeIndex.

Se divide conceptualmente en:

1. Variables temporales directas (raw):

    month
    day_of_month
    hour
    minute
    day_of_week

2. Variables temporales cíclicas:

    hour_sin
    hour_cos

    day_of_week_sin
    day_of_week_cos

    day_of_year_sin
    day_of_year_cos

    month_sin
    month_cos

La selección final de variables utilizadas por el modelo NO se realiza
en este módulo.

Eso será responsabilidad de:

    features/feature_selector.py

Principio
---------
Las variables temporales se calculan exclusivamente a partir del timestamp,
por lo que son conocidas tanto históricamente como para horizontes futuros.

Por ejemplo, podemos conocer con exactitud:

    mes
    día
    hora
    día de semana

para un instante futuro sin producir data leakage.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd


# =============================================================================
# EXCEPCIONES
# =============================================================================


class TemporalFeatureError(RuntimeError):
    """
    Error producido durante la generación de variables temporales.
    """

    pass


# =============================================================================
# VALIDACIONES
# =============================================================================


def _validate_datetime_index(
    df: pd.DataFrame,
) -> None:
    """
    Verifica que el DataFrame posea DatetimeIndex.
    """

    if not isinstance(
        df.index,
        pd.DatetimeIndex,
    ):
        raise TemporalFeatureError(
            "La generación de variables temporales requiere "
            "un DatetimeIndex."
        )


# =============================================================================
# VARIABLES TEMPORALES RAW
# =============================================================================


def create_raw_temporal_features(
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Genera variables temporales directas.

    Parameters
    ----------
    index : pandas.DatetimeIndex
        Índice temporal.

    Returns
    -------
    pandas.DataFrame

        month
        day_of_month
        hour
        minute
        day_of_week

    Convenciones
    ------------
    month
        1 ... 12

    day_of_month
        1 ... 31

    hour
        0 ... 23

    minute
        0 ... 59

    day_of_week
        0 = lunes
        1 = martes
        ...
        6 = domingo
    """

    features = pd.DataFrame(
        index=index
    )

    features[
        "month"
    ] = index.month

    features[
        "day_of_month"
    ] = index.day

    features[
        "hour"
    ] = index.hour

    features[
        "minute"
    ] = index.minute

    features[
        "day_of_week"
    ] = index.dayofweek

    return features


# =============================================================================
# HORA DECIMAL
# =============================================================================


def calculate_decimal_hour(
    index: pd.DatetimeIndex,
) -> np.ndarray:
    """
    Calcula la hora decimal.

    Fórmula
    -------

        hour_decimal =
            hour
            +
            minute / 60
            +
            second / 3600

    Ejemplos
    --------

        14:00 -> 14.00
        14:15 -> 14.25
        14:30 -> 14.50
        14:45 -> 14.75

    Esto resulta especialmente importante para resolución de 15 minutos.
    """

    return (
        index.hour.to_numpy(
            dtype=float
        )
        +
        index.minute.to_numpy(
            dtype=float
        )
        / 60.0
        +
        index.second.to_numpy(
            dtype=float
        )
        / 3600.0
    )


# =============================================================================
# HORA CÍCLICA
# =============================================================================


def create_hour_cyclic_features(
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Genera la representación cíclica de la hora.

    Se utiliza hora decimal:

        h = hour + minute / 60

    y período:

        T = 24

    Por lo tanto:

        hour_sin =
            sin(2*pi*h/24)

        hour_cos =
            cos(2*pi*h/24)

    Ventaja
    -------
    La distancia entre:

        23:45

    y:

        00:00

    queda representada correctamente como una distancia pequeña dentro
    del ciclo diario.
    """

    hour_decimal = calculate_decimal_hour(
        index
    )

    angle = (
        2.0
        * np.pi
        * hour_decimal
        / 24.0
    )

    return pd.DataFrame(
        {
            "hour_sin": np.sin(
                angle
            ),
            "hour_cos": np.cos(
                angle
            ),
        },
        index=index,
    )


# =============================================================================
# DÍA DE SEMANA CÍCLICO
# =============================================================================


def create_day_of_week_cyclic_features(
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Genera representación cíclica del día de semana.

    Convención:

        lunes   = 0
        martes  = 1
        ...
        domingo = 6

    Período:

        T = 7

    Fórmulas:

        day_of_week_sin =
            sin(2*pi*d/7)

        day_of_week_cos =
            cos(2*pi*d/7)
    """

    day_of_week = index.dayofweek.to_numpy(
        dtype=float
    )

    angle = (
        2.0
        * np.pi
        * day_of_week
        / 7.0
    )

    return pd.DataFrame(
        {
            "day_of_week_sin": np.sin(
                angle
            ),
            "day_of_week_cos": np.cos(
                angle
            ),
        },
        index=index,
    )


# =============================================================================
# DÍA DEL AÑO CÍCLICO
# =============================================================================


def create_day_of_year_cyclic_features(
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Genera representación cíclica de la posición dentro del año.

    Se utiliza:

        day_of_year

    con valores:

        1 ... 365

    o:

        1 ... 366

    para años bisiestos.

    El período se calcula individualmente según el año correspondiente.

    Esto evita asumir que todos los años tienen exactamente 365 días.
    """

    day_of_year = index.dayofyear.to_numpy(
        dtype=float
    )

    # -------------------------------------------------------------------------
    # Determinar si cada timestamp pertenece a un año bisiesto.
    # -------------------------------------------------------------------------

    days_in_year = np.where(
        index.is_leap_year,
        366.0,
        365.0,
    )

    # Restamos 1 para que el primer día del año corresponda al inicio del
    # ciclo, es decir, ángulo 0.
    position = (
        day_of_year
        - 1.0
    )

    angle = (
        2.0
        * np.pi
        * position
        / days_in_year
    )

    return pd.DataFrame(
        {
            "day_of_year_sin": np.sin(
                angle
            ),
            "day_of_year_cos": np.cos(
                angle
            ),
        },
        index=index,
    )


# =============================================================================
# MES CÍCLICO
# =============================================================================


def create_month_cyclic_features(
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Genera representación cíclica del mes.

    Los meses originales son:

        1 ... 12

    Para la codificación se utiliza:

        month_position = month - 1

    obteniendo:

        0 ... 11

    con período:

        T = 12

    Fórmulas:

        month_sin =
            sin(2*pi*(month-1)/12)

        month_cos =
            cos(2*pi*(month-1)/12)
    """

    month_position = (
        index.month.to_numpy(
            dtype=float
        )
        - 1.0
    )

    angle = (
        2.0
        * np.pi
        * month_position
        / 12.0
    )

    return pd.DataFrame(
        {
            "month_sin": np.sin(
                angle
            ),
            "month_cos": np.cos(
                angle
            ),
        },
        index=index,
    )


# =============================================================================
# TODAS LAS VARIABLES TEMPORALES
# =============================================================================


def create_all_temporal_features(
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Genera todas las variables temporales disponibles.

    Returns
    -------
    pandas.DataFrame

    Columnas:

        month
        day_of_month
        hour
        minute
        day_of_week

        hour_sin
        hour_cos

        day_of_week_sin
        day_of_week_cos

        day_of_year_sin
        day_of_year_cos

        month_sin
        month_cos
    """

    raw = create_raw_temporal_features(
        index
    )

    hour_cyclic = create_hour_cyclic_features(
        index
    )

    weekday_cyclic = (
        create_day_of_week_cyclic_features(
            index
        )
    )

    year_cyclic = (
        create_day_of_year_cyclic_features(
            index
        )
    )

    month_cyclic = (
        create_month_cyclic_features(
            index
        )
    )

    return pd.concat(
        [
            raw,
            hour_cyclic,
            weekday_cyclic,
            year_cyclic,
            month_cyclic,
        ],
        axis=1,
    )


# =============================================================================
# SELECCIÓN SEGÚN CONFIG
# =============================================================================


def create_configured_temporal_features(
    df: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Genera únicamente las variables temporales activadas en config.yaml.

    La configuración se obtiene desde:

        variables.temporal

    y:

        variables.cyclic

    Ejemplo
    -------

    variables:

        temporal:
            month: true
            day_of_month: true
            hour: true
            minute: true
            day_of_week: true

        cyclic:
            hour_sin: true
            hour_cos: true
            day_of_week_sin: true
            day_of_week_cos: true
            day_of_year_sin: true
            day_of_year_cos: true
            month_sin: true
            month_cos: true
    """

    _validate_datetime_index(
        df
    )

    temporal_config = config[
        "variables"
    ]["temporal"]

    cyclic_config = config[
        "variables"
    ]["cyclic"]

    all_features = create_all_temporal_features(
        df.index
    )

    selected_columns: list[str] = []

    # -------------------------------------------------------------------------
    # Variables raw
    # -------------------------------------------------------------------------

    for column in (
        "month",
        "day_of_month",
        "hour",
        "minute",
        "day_of_week",
    ):

        if temporal_config.get(
            column,
            False,
        ):

            selected_columns.append(
                column
            )

    # -------------------------------------------------------------------------
    # Variables cíclicas
    # -------------------------------------------------------------------------

    for column in (
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "day_of_year_sin",
        "day_of_year_cos",
        "month_sin",
        "month_cos",
    ):

        if cyclic_config.get(
            column,
            False,
        ):

            selected_columns.append(
                column
            )

    return all_features[
        selected_columns
    ].copy()


# =============================================================================
# AGREGAR FEATURES AL DATASET
# =============================================================================


def add_temporal_features(
    df: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Agrega las variables temporales configuradas al dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset limpio.

    config
        Configuración completa.

    Returns
    -------
    pandas.DataFrame
        Copia del dataset con las variables temporales agregadas.
    """

    _validate_datetime_index(
        df
    )

    result = df.copy()

    temporal_features = (
        create_configured_temporal_features(
            result,
            config,
        )
    )

    # -------------------------------------------------------------------------
    # Evitar sobrescrituras silenciosas.
    # -------------------------------------------------------------------------

    duplicated_columns = (
        set(result.columns)
        & set(temporal_features.columns)
    )

    if duplicated_columns:

        raise TemporalFeatureError(
            "El dataset ya contiene variables temporales "
            "con los siguientes nombres: "
            f"{sorted(duplicated_columns)}"
        )

    result = pd.concat(
        [
            result,
            temporal_features,
        ],
        axis=1,
    )

    print()
    print("VARIABLES TEMPORALES")

    print(
        f"  Generadas: {len(temporal_features.columns)}"
    )

    print(
        "  Columnas: "
        f"{temporal_features.columns.tolist()}"
    )

    return result