"""
preprocessing/alignment.py

Resolución y alineación temporal de las fuentes de datos de
Load_Forecast_API.

Responsabilidad
---------------
Este módulo recibe:

    - datos eléctricos en su resolución nativa;
    - datos meteorológicos horarios;

y los lleva a la resolución de trabajo seleccionada:

    15min
    1h

Finalmente, ambas fuentes quedan expresadas sobre el mismo índice temporal.

NO realiza:

    - tratamiento de ceros;
    - imputación general de NaN;
    - tratamiento de outliers;
    - escalado;
    - feature engineering.

Reglas actuales
---------------

Resolución 15min:

    energía 15 min
        +
    meteorología 1 h -> interpolación temporal 15 min

Resolución 1h:

    energía 15 min -> promedio horario
        +
    meteorología 1 h

La meteorología se alinea finalmente al índice temporal de energía.
"""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from config.defaults import (
    get_pandas_frequency,
)


# =============================================================================
# EXCEPCIONES
# =============================================================================


class AlignmentError(RuntimeError):
    """
    Error producido durante la alineación temporal.
    """

    pass


# =============================================================================
# VALIDACIONES
# =============================================================================


def _validate_datetime_index(
    df: pd.DataFrame,
    name: str,
) -> None:
    """
    Verifica que un DataFrame posea DatetimeIndex.
    """

    if not isinstance(
        df.index,
        pd.DatetimeIndex,
    ):
        raise AlignmentError(
            f"{name} debe poseer un DatetimeIndex."
        )


def _validate_unique_index(
    df: pd.DataFrame,
    name: str,
) -> None:
    """
    Verifica que no existan timestamps duplicados.

    No resolvemos duplicados automáticamente porque hacerlo mediante mean(),
    first(), last(), etc. implica una decisión sobre los datos.

    Preferimos detectar explícitamente el problema.
    """

    duplicated = int(
        df.index.duplicated(
            keep=False
        ).sum()
    )

    if duplicated > 0:
        raise AlignmentError(
            f"{name} contiene {duplicated} filas con "
            "timestamps duplicados. Deben resolverse antes "
            "de realizar la alineación temporal."
        )


# =============================================================================
# ENERGÍA
# =============================================================================


def align_energy_resolution(
    energy_df: pd.DataFrame,
    *,
    resolution: str,
) -> pd.DataFrame:
    """
    Lleva los datos eléctricos a la resolución de trabajo.

    Parameters
    ----------
    energy_df : pandas.DataFrame
        Datos eléctricos con DatetimeIndex.

    resolution : str
        Resolución seleccionada:

            "15min"
            "1h"

    Returns
    -------
    pandas.DataFrame
        Energía en la resolución solicitada.

    Reglas
    ------
    15min
        Se construye explícitamente la grilla temporal mediante asfreq().
        Si existen timestamps faltantes aparecerán como NaN.

    1h
        Las observaciones de 15 minutos se agregan mediante promedio horario.

        Esto reproduce el criterio utilizado por el modelo original.
    """

    _validate_datetime_index(
        energy_df,
        "energy_df",
    )

    _validate_unique_index(
        energy_df,
        "energy_df",
    )

    df = energy_df.sort_index().copy()

    if resolution == "15min":

        return df.asfreq(
            "15min"
        )

    if resolution == "1h":

        return df.resample(
            "1h"
        ).mean()

    raise AlignmentError(
        f"Resolución no soportada: {resolution!r}"
    )


# =============================================================================
# METEOROLOGÍA
# =============================================================================


def align_weather_resolution(
    weather_df: pd.DataFrame,
    *,
    resolution: str,
) -> pd.DataFrame:
    """
    Lleva los datos meteorológicos a la resolución seleccionada.

    Parameters
    ----------
    weather_df : pandas.DataFrame
        Datos meteorológicos horarios.

    resolution : str
        "15min" o "1h".

    Returns
    -------
    pandas.DataFrame
        Meteorología en la resolución solicitada.

    Resolución 15min
    ----------------
    Se crea una grilla de 15 minutos y se interpolan temporalmente únicamente
    los puntos interiores.

    Ejemplo:

        10:00 -> 20
        11:00 -> 24

    genera aproximadamente:

        10:00 -> 20
        10:15 -> 21
        10:30 -> 22
        10:45 -> 23
        11:00 -> 24

    Resolución 1h
    -------------
    Se conserva la frecuencia horaria.

    Importante
    ----------
    limit_area="inside" evita extrapolar fuera del intervalo realmente
    observado.
    """

    _validate_datetime_index(
        weather_df,
        "weather_df",
    )

    _validate_unique_index(
        weather_df,
        "weather_df",
    )

    df = weather_df.sort_index().copy()

    if resolution == "15min":

        # -------------------------------------------------------------
        # No usamos simplemente asfreq("15min").interpolate()
        # sin antes construir explícitamente una grilla.
        #
        # De esta manera quedan representados todos los instantes
        # intermedios.
        # -------------------------------------------------------------

        start = df.index.min().floor(
            "15min"
        )

        end = df.index.max().ceil(
            "15min"
        )

        new_index = pd.date_range(
            start=start,
            end=end,
            freq="15min",
        )

        df = df.reindex(
            new_index
        )

        df.index.name = weather_df.index.name

        # -------------------------------------------------------------
        # Interpolación temporal
        # -------------------------------------------------------------

        df = df.interpolate(
            method="time",
            limit_area="inside",
        )

        return df

    if resolution == "1h":

        # Los archivos SMN ya son horarios.
        #
        # asfreq hace explícita la grilla y permite detectar horas
        # faltantes como NaN.
        return df.asfreq(
            "1h"
        )

    raise AlignmentError(
        f"Resolución no soportada: {resolution!r}"
    )


# =============================================================================
# ALINEACIÓN ENTRE FUENTES
# =============================================================================


def align_weather_to_energy(
    energy_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Alinea meteorología exactamente al índice temporal de energía.

    La energía se utiliza como referencia temporal principal del dataset.

    Parameters
    ----------
    energy_df : pandas.DataFrame
        Energía ya llevada a la resolución de trabajo.

    weather_df : pandas.DataFrame
        Meteorología ya llevada a la misma resolución.

    Returns
    -------
    pandas.DataFrame
        Meteorología con exactamente el mismo índice que energy_df.

    Importante
    ----------
    reindex() NO inventa datos.

    Si existen instantes eléctricos fuera de la cobertura meteorológica,
    aparecerán como NaN.

    Esos casos serán tratados posteriormente de forma explícita.
    """

    _validate_datetime_index(
        energy_df,
        "energy_df",
    )

    _validate_datetime_index(
        weather_df,
        "weather_df",
    )

    return weather_df.reindex(
        energy_df.index
    )


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================


def align_data_sources(
    energy_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Lleva energía y meteorología a la resolución configurada y las alinea.

    Parameters
    ----------
    energy_df : pandas.DataFrame
        Energía cruda.

    weather_df : pandas.DataFrame
        Meteorología cruda.

    config : Mapping
        Configuración completa.

    Returns
    -------
    tuple
        (
            energy_aligned,
            weather_aligned
        )

    Ambos DataFrames tendrán:

        - la misma resolución;
        - el mismo índice temporal;
        - la misma cantidad de filas.
    """

    resolution = config[
        "resolution"
    ]["value"]

    # Verificación adicional utilizando la configuración central.
    #
    # Además de validar el nombre, esto mantiene la definición de
    # frecuencias concentrada en config/defaults.py.
    expected_frequency = get_pandas_frequency(
        resolution
    )

    print()
    print("=" * 70)
    print("ALINEACIÓN TEMPORAL")
    print("=" * 70)

    print(
        f"Resolución seleccionada: {resolution}"
    )

    print(
        f"Frecuencia pandas: {expected_frequency}"
    )

    # -------------------------------------------------------------------------
    # Energía
    # -------------------------------------------------------------------------

    energy_aligned = align_energy_resolution(
        energy_df,
        resolution=resolution,
    )

    # -------------------------------------------------------------------------
    # Meteorología
    # -------------------------------------------------------------------------

    weather_resampled = align_weather_resolution(
        weather_df,
        resolution=resolution,
    )

    weather_aligned = align_weather_to_energy(
        energy_aligned,
        weather_resampled,
    )

    # -------------------------------------------------------------------------
    # Verificación final
    # -------------------------------------------------------------------------

    if not energy_aligned.index.equals(
        weather_aligned.index
    ):
        raise AlignmentError(
            "La alineación temporal no produjo índices idénticos."
        )

    # -------------------------------------------------------------------------
    # Información
    # -------------------------------------------------------------------------

    print()
    print("ENERGÍA")

    print(
        f"  Shape: {energy_aligned.shape}"
    )

    print(
        f"  Desde: {energy_aligned.index.min()}"
    )

    print(
        f"  Hasta: {energy_aligned.index.max()}"
    )

    print(
        "  NaN totales: "
        f"{int(energy_aligned.isna().sum().sum())}"
    )

    print()
    print("METEOROLOGÍA")

    print(
        f"  Shape: {weather_aligned.shape}"
    )

    print(
        f"  Desde: {weather_aligned.index.min()}"
    )

    print(
        f"  Hasta: {weather_aligned.index.max()}"
    )

    print(
        "  NaN totales: "
        f"{int(weather_aligned.isna().sum().sum())}"
    )

    return (
        energy_aligned,
        weather_aligned,
    )