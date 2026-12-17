"""
preprocessing/cleaning.py

Coordinador del preprocesamiento de Load_Forecast_API.

Responsabilidad
---------------
Este módulo coordina las operaciones de limpieza y preparación temporal
anteriores al feature engineering y al split train/validation/test.

Flujo actual
------------

energy_raw + weather_raw
        │
        ▼
resolución y alineación
        │
        ▼
tratamiento de ceros
        │
        ▼
tratamiento de NaN
        │
        ▼
tratamiento de outliers del target
        │
        ▼
energy_clean + weather_clean
        │
        ▼
dataset combinado

IMPORTANTE
----------
El scaling NO se realiza aquí.

El escalado debe ejecutarse después del split temporal para garantizar:

    fit -> TRAIN

    transform -> TRAIN
    transform -> VALIDATION
    transform -> TEST

y evitar data leakage.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from preprocessing.alignment import (
    align_data_sources,
)

from preprocessing.nan import (
    replace_nan_in_dataframe,
)

from preprocessing.outliers import (
    replace_outliers_in_series,
)

from preprocessing.zeros import (
    replace_zeros_in_dataframe,
)


# =============================================================================
# EXCEPCIONES
# =============================================================================


class CleaningError(RuntimeError):
    """
    Error general durante el preprocesamiento.
    """

    pass


# =============================================================================
# CONSTANTES
# =============================================================================


# Variables eléctricas conocidas actualmente.
#
# No exigimos que todas estén presentes. Se seleccionan solamente las
# disponibles en el DataFrame.

KNOWN_ENERGY_COLUMNS = (
    "Potencia Activa",
    "Energía Activa",
    "Energía Reactiva",
)


# Variables meteorológicas provenientes actualmente del SMN.

KNOWN_WEATHER_COLUMNS = (
    "TEMP",
    "HUM",
    "PNM",
    "DD",
    "FF",
)


# =============================================================================
# UTILIDADES
# =============================================================================


def _existing_columns(
    df: pd.DataFrame,
    candidates: tuple[str, ...],
) -> list[str]:
    """
    Devuelve únicamente las columnas candidatas presentes en el DataFrame.
    """

    return [
        column
        for column in candidates
        if column in df.columns
    ]


def _count_zeros(
    df: pd.DataFrame,
    columns: list[str],
) -> int:
    """
    Cuenta ceros en un conjunto de columnas.
    """

    if not columns:
        return 0

    return int(
        (df[columns] == 0)
        .sum()
        .sum()
    )


def _count_nan(
    df: pd.DataFrame,
    columns: list[str],
) -> int:
    """
    Cuenta NaN en un conjunto de columnas.
    """

    if not columns:
        return 0

    return int(
        df[columns]
        .isna()
        .sum()
        .sum()
    )


# =============================================================================
# CEROS ENERGÉTICOS
# =============================================================================


def clean_energy_zeros(
    energy_df: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Trata los ceros de las variables energéticas.

    El método se obtiene desde:

        preprocessing.zeros.method

    Para similar_days también utiliza:

        alpha
        beta
    """

    zero_config = config[
        "preprocessing"
    ]["zeros"]

    method = zero_config[
        "energy_method"
    ]

    alpha = zero_config.get(
        "alpha",
        0.5,
    )

    beta = zero_config.get(
        "beta",
        0.3,
    )

    columns = _existing_columns(
        energy_df,
        KNOWN_ENERGY_COLUMNS,
    )

    print()
    print("TRATAMIENTO DE CEROS - ENERGÍA")
    print(
        f"  Método: {method}"
    )

    if not columns:

        print(
            "  No se encontraron columnas energéticas compatibles."
        )

        return energy_df.copy()

    return replace_zeros_in_dataframe(
        energy_df,
        columns=columns,
        method=method,
        alpha=alpha,
        beta=beta,
    )


# =============================================================================
# NaN ENERGÉTICOS
# =============================================================================


def clean_energy_nan(
    energy_df: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Trata los NaN de las variables energéticas.

    El método se obtiene desde:

        preprocessing.nan.energy_method

    Actualmente el valor esperado es:

        similar_days
    """

    preprocessing_config = config[
        "preprocessing"
    ]

    nan_config = preprocessing_config[
        "nan"
    ]

    zero_config = preprocessing_config[
        "zeros"
    ]

    method = nan_config[
        "energy_method"
    ]

    # Los pesos pertenecen conceptualmente al método similar_days.
    # Reutilizamos los mismos definidos para ceros.

    alpha = zero_config.get(
        "alpha",
        0.5,
    )

    beta = zero_config.get(
        "beta",
        0.3,
    )

    columns = _existing_columns(
        energy_df,
        KNOWN_ENERGY_COLUMNS,
    )

    print()
    print("TRATAMIENTO DE NaN - ENERGÍA")
    print(
        f"  Método: {method}"
    )

    return replace_nan_in_dataframe(
        energy_df,
        columns=columns,
        method=method,
        alpha=alpha,
        beta=beta,
    )


# =============================================================================
# CEROS + NaN METEOROLÓGICOS
# =============================================================================


def clean_weather_missing(
    weather_df: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Trata ceros y NaN meteorológicos.

    Criterio actual
    ---------------
    Para meteorología se definió:

        ceros -> considerar faltantes
        NaN   -> interpolación lineal temporal

    Por lo tanto:

        0
        ↓
        NaN
        ↓
        interpolación

    IMPORTANTE
    ----------
    Este criterio se aplica solamente a las variables meteorológicas
    seleccionadas como susceptibles de limpieza.

    La operación se realiza antes del feature engineering.
    """

    nan_config = config[
        "preprocessing"
    ]["nan"]

    method = nan_config[
        "weather_method"
    ]

    result = weather_df.copy()

    columns = _existing_columns(
        result,
        KNOWN_WEATHER_COLUMNS,
    )

    print()
    print("TRATAMIENTO METEOROLÓGICO")
    print(
        f"  Método NaN: {method}"
    )

    if not columns:

        print(
            "  No se encontraron columnas meteorológicas compatibles."
        )

        return result

    # -------------------------------------------------------------------------
    # Ceros -> NaN
    # -------------------------------------------------------------------------

    for column in columns:

        zero_count = int(
            (result[column] == 0)
            .sum()
        )

        if zero_count > 0:

            result.loc[
                result[column] == 0,
                column,
            ] = np.nan

        print(
            f"  {column}: "
            f"{zero_count} ceros convertidos a NaN"
        )

    # -------------------------------------------------------------------------
    # Imputación
    # -------------------------------------------------------------------------

    result = replace_nan_in_dataframe(
        result,
        columns=columns,
        method=method,
    )

    return result


# =============================================================================
# OUTLIERS TARGET
# =============================================================================


def clean_target_outliers(
    energy_df: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.Series,
]:
    """
    Detecta y trata outliers de la variable objetivo.

    Conserva simultáneamente:

        target original

    y:

        target limpio

    Ejemplo:

        Potencia Activa
        Potencia Activa_clean

    Returns
    -------
    tuple
        (
            dataframe,
            outlier_mask
        )
    """

    result = energy_df.copy()

    target_column = config[
        "data"
    ]["energy"]["target_column"]

    if target_column not in result.columns:

        raise CleaningError(
            "No se encontró la variable objetivo "
            f"{target_column!r} en los datos eléctricos."
        )

    outlier_config = config[
        "preprocessing"
    ]["outliers"]

    enabled = outlier_config[
        "enabled"
    ]

    clean_target_column = config["data"]["energy"]["clean_target_column"]

    # -------------------------------------------------------------------------
    # Outliers deshabilitados
    # -------------------------------------------------------------------------

    if not enabled:

        print()
        print("TRATAMIENTO DE OUTLIERS")
        print("  Deshabilitado.")

        result[
            clean_target_column
        ] = result[
            target_column
        ].copy()

        mask = pd.Series(
            False,
            index=result.index,
            dtype=bool,
        )

        return (
            result,
            mask,
        )

    method = outlier_config[
        "method"
    ]

    window = outlier_config.get(
        "window",
        96,
    )

    std_multiplier = outlier_config.get(
        "std_multiplier",
        3.0,
    )

    iqr_multiplier = outlier_config.get(
        "iqr_multiplier",
        1.5,
    )

    print()
    print("TRATAMIENTO DE OUTLIERS")
    print(
        f"  Target: {target_column}"
    )
    print(
        f"  Método: {method}"
    )

    (
        clean_target,
        outlier_mask,
    ) = replace_outliers_in_series(
        result[target_column],
        method=method,
        window=window,
        std_multiplier=std_multiplier,
        iqr_multiplier=iqr_multiplier,
    )

    result[
        clean_target_column
    ] = clean_target

    print(
        "  Outliers detectados: "
        f"{int(outlier_mask.sum())}"
    )

    return (
        result,
        outlier_mask,
    )


# =============================================================================
# COMBINACIÓN
# =============================================================================


def combine_clean_data(
    energy_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combina energía y meteorología ya alineadas y limpias.

    Se exige que ambos índices sean idénticos.
    """

    if not energy_df.index.equals(
        weather_df.index
    ):

        raise CleaningError(
            "No se pueden combinar energía y meteorología: "
            "los índices temporales no son idénticos."
        )

    overlapping_columns = (
        set(energy_df.columns)
        & set(weather_df.columns)
    )

    if overlapping_columns:

        raise CleaningError(
            "Existen nombres de columnas repetidos entre energía "
            "y meteorología: "
            f"{sorted(overlapping_columns)}"
        )

    return pd.concat(
        [
            energy_df,
            weather_df,
        ],
        axis=1,
    )


# =============================================================================
# PREPROCESAMIENTO COMPLETO
# =============================================================================


def preprocess_data(
    energy_raw: pd.DataFrame,
    weather_raw: pd.DataFrame,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Ejecuta el preprocesamiento anterior al feature engineering.

    Flujo
    -----
    1. Resolución y alineación.
    2. Tratamiento de ceros energéticos.
    3. Tratamiento de NaN energéticos.
    4. Tratamiento de ceros/NaN meteorológicos.
    5. Tratamiento de outliers del target.
    6. Combinación del dataset.

    Returns
    -------
    dict

        {
            "energy_aligned": ...,
            "weather_aligned": ...,
            "energy_clean": ...,
            "weather_clean": ...,
            "dataset_clean": ...,
            "outlier_mask": ...,
        }
    """

    print()
    print("#" * 70)
    print("BLOQUE DE PREPROCESAMIENTO")
    print("#" * 70)

    # -------------------------------------------------------------------------
    # 1. Resolución y alineación
    # -------------------------------------------------------------------------

    (
        energy_aligned,
        weather_aligned,
    ) = align_data_sources(
        energy_raw,
        weather_raw,
        config,
    )

    # -------------------------------------------------------------------------
    # Estadísticas iniciales
    # -------------------------------------------------------------------------

    energy_columns = _existing_columns(
        energy_aligned,
        KNOWN_ENERGY_COLUMNS,
    )

    weather_columns = _existing_columns(
        weather_aligned,
        KNOWN_WEATHER_COLUMNS,
    )

    initial_energy_zeros = _count_zeros(
        energy_aligned,
        energy_columns,
    )

    initial_energy_nan = _count_nan(
        energy_aligned,
        energy_columns,
    )

    initial_weather_zeros = _count_zeros(
        weather_aligned,
        weather_columns,
    )

    initial_weather_nan = _count_nan(
        weather_aligned,
        weather_columns,
    )

    # -------------------------------------------------------------------------
    # 2. Ceros energéticos
    # -------------------------------------------------------------------------

    energy_clean = clean_energy_zeros(
        energy_aligned,
        config,
    )

    # -------------------------------------------------------------------------
    # 3. NaN energéticos
    # -------------------------------------------------------------------------

    energy_clean = clean_energy_nan(
        energy_clean,
        config,
    )

    # -------------------------------------------------------------------------
    # 4. Meteorología
    # -------------------------------------------------------------------------

    weather_clean = clean_weather_missing(
        weather_aligned,
        config,
    )

    # -------------------------------------------------------------------------
    # 5. Outliers target
    # -------------------------------------------------------------------------

    (
        energy_clean,
        outlier_mask,
    ) = clean_target_outliers(
        energy_clean,
        config,
    )

    # -------------------------------------------------------------------------
    # 6. Dataset conjunto
    # -------------------------------------------------------------------------

    dataset_clean = combine_clean_data(
        energy_clean,
        weather_clean,
    )

    # -------------------------------------------------------------------------
    # Estadísticas finales
    # -------------------------------------------------------------------------

    final_energy_zeros = _count_zeros(
        energy_clean,
        energy_columns,
    )

    final_energy_nan = _count_nan(
        energy_clean,
        energy_columns,
    )

    final_weather_zeros = _count_zeros(
        weather_clean,
        weather_columns,
    )

    final_weather_nan = _count_nan(
        weather_clean,
        weather_columns,
    )

    print()
    print("=" * 70)
    print("RESUMEN PREPROCESAMIENTO")
    print("=" * 70)

    print()
    print("ENERGÍA")

    print(
        f"  Ceros iniciales: {initial_energy_zeros}"
    )

    print(
        f"  Ceros finales:   {final_energy_zeros}"
    )

    print(
        f"  NaN iniciales:   {initial_energy_nan}"
    )

    print(
        f"  NaN finales:     {final_energy_nan}"
    )

    print()
    print("METEOROLOGÍA")

    print(
        f"  Ceros iniciales: {initial_weather_zeros}"
    )

    print(
        f"  Ceros finales:   {final_weather_zeros}"
    )

    print(
        f"  NaN iniciales:   {initial_weather_nan}"
    )

    print(
        f"  NaN finales:     {final_weather_nan}"
    )

    print()
    print(
        "Outliers target: "
        f"{int(outlier_mask.sum())}"
    )

    print(
        "Shape dataset combinado: "
        f"{dataset_clean.shape}"
    )

    print(
        "Rango temporal: "
        f"{dataset_clean.index.min()} "
        "-> "
        f"{dataset_clean.index.max()}"
    )

    return {
        "energy_aligned": energy_aligned,
        "weather_aligned": weather_aligned,
        "energy_clean": energy_clean,
        "weather_clean": weather_clean,
        "dataset_clean": dataset_clean,
        "outlier_mask": outlier_mask,
    }


# =============================================================================
# INTEGRACIÓN CON PIPELINECONTEXT
# =============================================================================


def preprocess_context(
    context: Any,
) -> None:
    """
    Ejecuta el preprocesamiento utilizando PipelineContext.

    Requiere previamente:

        context.data["energy_raw"]
        context.data["weather_raw"]

    Genera:

        context.data["energy_aligned"]
        context.data["weather_aligned"]
        context.data["energy_clean"]
        context.data["weather_clean"]
        context.data["dataset_clean"]

        context.analysis["outlier_mask"]
    """

    if "energy_raw" not in context.data:

        raise CleaningError(
            "No existe context.data['energy_raw']. "
            "Debe ejecutarse primero la etapa de carga de datos."
        )

    if "weather_raw" not in context.data:

        raise CleaningError(
            "No existe context.data['weather_raw']. "
            "Debe ejecutarse primero la etapa de carga de datos."
        )

    results = preprocess_data(
        energy_raw=context.data[
            "energy_raw"
        ],
        weather_raw=context.data[
            "weather_raw"
        ],
        config=context.config,
    )

    context.data[
        "energy_aligned"
    ] = results[
        "energy_aligned"
    ]

    context.data[
        "weather_aligned"
    ] = results[
        "weather_aligned"
    ]

    context.data[
        "energy_clean"
    ] = results[
        "energy_clean"
    ]

    context.data[
        "weather_clean"
    ] = results[
        "weather_clean"
    ]

    context.data[
        "dataset_clean"
    ] = results[
        "dataset_clean"
    ]

    context.analysis[
        "outlier_mask"
    ] = results[
        "outlier_mask"
    ]