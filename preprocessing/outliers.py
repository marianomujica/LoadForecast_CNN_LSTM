"""
preprocessing/outliers.py

Detección y tratamiento de outliers para Load_Forecast_API.

Responsabilidad
---------------
Este módulo identifica valores atípicos en series temporales y permite
reemplazarlos por valores considerados representativos del comportamiento
local de la señal.

Método principal implementado actualmente:

    rolling_std

También se deja disponible:

    iqr
    none

El método rolling_std está especialmente orientado al tratamiento de la
variable objetivo de demanda/potencia activa.

IMPORTANTE
----------
Este módulo NO realiza:

    - tratamiento de ceros;
    - imputación general de NaN;
    - resampleo;
    - alineación temporal;
    - escalado;
    - feature engineering.

La coordinación de todas estas operaciones se realizará posteriormente en:

    preprocessing/cleaning.py
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


# =============================================================================
# EXCEPCIONES
# =============================================================================


class OutlierTreatmentError(RuntimeError):
    """
    Error producido durante la detección o tratamiento de outliers.
    """

    pass


# =============================================================================
# RESULTADOS DE DETECCIÓN
# =============================================================================


def _empty_outlier_mask(
    series: pd.Series,
) -> pd.Series:
    """
    Genera una máscara booleana sin outliers.

    Se utiliza principalmente cuando:

        method = "none"
    """

    return pd.Series(
        False,
        index=series.index,
        dtype=bool,
    )


# =============================================================================
# ROLLING STD
# =============================================================================


def detect_outliers_rolling_std(
    series: pd.Series,
    *,
    window: int,
    std_multiplier: float,
) -> tuple[
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """
    Detecta outliers mediante media y desviación estándar móvil.

    Para cada instante t se calculan:

        mu_t = media móvil

        sigma_t = desviación estándar móvil

    y los límites:

        lower_t = mu_t - k * sigma_t

        upper_t = mu_t + k * sigma_t

    donde:

        k = std_multiplier

    Un valor se considera outlier cuando:

        x_t < lower_t

    o:

        x_t > upper_t

    Parameters
    ----------
    series : pandas.Series
        Serie temporal a analizar.

    window : int
        Número de observaciones utilizadas por la ventana móvil.

        Por ejemplo, para resolución de 15 minutos:

            window = 96

        representa 24 horas.

    std_multiplier : float
        Cantidad de desviaciones estándar utilizadas para construir los
        límites.

    Returns
    -------
    tuple
        (
            outlier_mask,
            rolling_mean,
            rolling_std
        )

    Notes
    -----
    La ventana se desplaza una observación hacia atrás antes de calcular los
    límites.

    Es decir:

        series.shift(1).rolling(...)

    De esta forma el valor x_t que estamos evaluando NO participa en el
    cálculo de su propia referencia.

    Esto es preferible para evitar que un valor extremo ensanche
    artificialmente sus propios límites.
    """

    if window <= 1:

        raise OutlierTreatmentError(
            "window debe ser mayor que 1."
        )

    if std_multiplier <= 0:

        raise OutlierTreatmentError(
            "std_multiplier debe ser mayor que 0."
        )

    numeric_series = pd.to_numeric(
        series,
        errors="coerce",
    )

    # -------------------------------------------------------------------------
    # Referencia histórica
    # -------------------------------------------------------------------------
    #
    # shift(1) garantiza que x_t no se utiliza para construir los límites
    # contra los cuales será evaluado.
    #

    reference = numeric_series.shift(
        1
    )

    rolling_mean = reference.rolling(
        window=window,
        min_periods=window,
    ).mean()

    rolling_std = reference.rolling(
        window=window,
        min_periods=window,
    ).std()

    # -------------------------------------------------------------------------
    # Límites
    # -------------------------------------------------------------------------

    lower_limit = (
        rolling_mean
        - std_multiplier * rolling_std
    )

    upper_limit = (
        rolling_mean
        + std_multiplier * rolling_std
    )

    # -------------------------------------------------------------------------
    # Detección
    # -------------------------------------------------------------------------

    outlier_mask = (
        (numeric_series < lower_limit)
        |
        (numeric_series > upper_limit)
    )

    # Los NaN no deben marcarse como outliers.
    outlier_mask = (
        outlier_mask
        & numeric_series.notna()
    )

    return (
        outlier_mask,
        rolling_mean,
        rolling_std,
    )


def replace_outliers_rolling_std(
    series: pd.Series,
    *,
    window: int,
    std_multiplier: float,
) -> tuple[
    pd.Series,
    pd.Series,
]:
    """
    Detecta y reemplaza outliers mediante rolling_std.

    El valor atípico se reemplaza por la media móvil histórica utilizada como
    referencia.

    Parameters
    ----------
    series : pandas.Series
        Serie original.

    window : int
        Tamaño de ventana.

    std_multiplier : float
        Número de desviaciones estándar para los límites.

    Returns
    -------
    tuple
        (
            serie_corregida,
            mascara_outliers
        )

    Importante
    ----------
    Los valores originales NO se sobrescriben.

    Se devuelve una copia corregida para permitir conservar tanto:

        target original

    como:

        target limpio

    dentro del pipeline.
    """

    (
        outlier_mask,
        rolling_mean,
        _,
    ) = detect_outliers_rolling_std(
        series,
        window=window,
        std_multiplier=std_multiplier,
    )

    result = series.copy()

    replaceable_mask = (
        outlier_mask
        & rolling_mean.notna()
    )

    result.loc[
        replaceable_mask
    ] = rolling_mean.loc[
        replaceable_mask
    ]

    return (
        result,
        outlier_mask,
    )


# =============================================================================
# IQR
# =============================================================================


def detect_outliers_iqr(
    series: pd.Series,
    *,
    multiplier: float = 1.5,
) -> pd.Series:
    """
    Detecta outliers mediante el rango intercuartílico (IQR).

    Se calculan:

        Q1 = percentil 25

        Q3 = percentil 75

        IQR = Q3 - Q1

    y:

        lower = Q1 - multiplier * IQR

        upper = Q3 + multiplier * IQR

    Parameters
    ----------
    series : pandas.Series
        Serie a analizar.

    multiplier : float
        Multiplicador del IQR.

    Returns
    -------
    pandas.Series
        Máscara booleana indicando los outliers.

    Notes
    -----
    Este método es GLOBAL.

    Por eso puede ser menos apropiado para una demanda eléctrica con fuerte
    estructura temporal y estacional.

    Se incluye como alternativa para experimentación futura.
    """

    if multiplier <= 0:

        raise OutlierTreatmentError(
            "El multiplicador IQR debe ser mayor que 0."
        )

    numeric_series = pd.to_numeric(
        series,
        errors="coerce",
    )

    q1 = numeric_series.quantile(
        0.25
    )

    q3 = numeric_series.quantile(
        0.75
    )

    iqr = (
        q3
        - q1
    )

    lower_limit = (
        q1
        - multiplier * iqr
    )

    upper_limit = (
        q3
        + multiplier * iqr
    )

    mask = (
        (numeric_series < lower_limit)
        |
        (numeric_series > upper_limit)
    )

    return (
        mask
        & numeric_series.notna()
    )


def replace_outliers_iqr(
    series: pd.Series,
    *,
    multiplier: float = 1.5,
) -> tuple[
    pd.Series,
    pd.Series,
]:
    """
    Detecta outliers mediante IQR y los reemplaza por la mediana global.

    Este método queda disponible principalmente para experimentación.
    """

    mask = detect_outliers_iqr(
        series,
        multiplier=multiplier,
    )

    result = series.copy()

    median_value = pd.to_numeric(
        series,
        errors="coerce",
    ).median()

    result.loc[
        mask
    ] = median_value

    return (
        result,
        mask,
    )


# =============================================================================
# SELECTOR GENERAL
# =============================================================================


def replace_outliers_in_series(
    series: pd.Series,
    *,
    method: str,
    window: int = 96,
    std_multiplier: float = 3.0,
    iqr_multiplier: float = 1.5,
) -> tuple[
    pd.Series,
    pd.Series,
]:
    """
    Aplica el método de tratamiento de outliers seleccionado.

    Métodos soportados
    ------------------
    rolling_std
        Media y desviación estándar móviles.

    iqr
        Rango intercuartílico global.

    none
        No realiza ninguna modificación.

    Returns
    -------
    tuple
        (
            serie_corregida,
            mascara_outliers
        )
    """

    method = (
        method
        .strip()
        .lower()
    )

    if method == "none":

        return (
            series.copy(),
            _empty_outlier_mask(series),
        )

    if method == "rolling_std":

        return replace_outliers_rolling_std(
            series,
            window=window,
            std_multiplier=std_multiplier,
        )

    if method == "iqr":

        return replace_outliers_iqr(
            series,
            multiplier=iqr_multiplier,
        )

    raise OutlierTreatmentError(
        f"Método de tratamiento de outliers "
        f"no soportado: {method!r}"
    )


# =============================================================================
# DATAFRAME
# =============================================================================


def replace_outliers_in_dataframe(
    df: pd.DataFrame,
    *,
    columns: Iterable[str],
    method: str,
    window: int = 96,
    std_multiplier: float = 3.0,
    iqr_multiplier: float = 1.5,
) -> tuple[
    pd.DataFrame,
    dict[str, pd.Series],
]:
    """
    Aplica el tratamiento de outliers a varias columnas.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset original.

    columns : Iterable[str]
        Columnas sobre las cuales aplicar el tratamiento.

    method : str
        Método seleccionado.

    Returns
    -------
    tuple
        (
            dataframe_corregido,
            mascaras_por_columna
        )

    Las máscaras permiten posteriormente:

        - contar outliers;
        - graficarlos;
        - guardar estadísticas;
        - comparar datos originales y corregidos.
    """

    result = df.copy()

    masks: dict[
        str,
        pd.Series,
    ] = {}

    for column in columns:

        if column not in result.columns:

            continue

        (
            corrected_series,
            outlier_mask,
        ) = replace_outliers_in_series(
            result[column],
            method=method,
            window=window,
            std_multiplier=std_multiplier,
            iqr_multiplier=iqr_multiplier,
        )

        result[column] = corrected_series

        masks[column] = outlier_mask

        outlier_count = int(
            outlier_mask.sum()
        )

        print(
            f"  {column}: "
            f"{outlier_count} outliers detectados"
        )

    return (
        result,
        masks,
    )