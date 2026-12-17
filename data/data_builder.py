"""
data/data_builder.py

Coordinador del bloque de datos de Load_Forecast_API.

Responsabilidad
---------------
Este módulo conecta las distintas fuentes de datos utilizadas por el
pipeline.

Actualmente coordina:

    - datos eléctricos;
    - datos meteorológicos;
    - descarga opcional de datos meteorológicos.

El objetivo es que el resto del proyecto no necesite conocer los detalles
de lectura de CSV, TXT o descarga desde Internet.

Flujo actual
------------

config.yaml
    │
    ▼
data_builder.py
    │
    ├── Energía
    │       │
    │       └── energy_loader.py
    │               │
    │               ▼
    │       DataFrame energía
    │       resolución nativa
    │
    └── Meteorología
            │
            ├── download = True
            │       │
            │       └── weather_downloader.py
            │
            └── weather_loader.py
                    │
                    ▼
            DataFrame meteorología
            resolución nativa

Este módulo NO realiza:

    - resampleo;
    - interpolación;
    - tratamiento de ceros;
    - tratamiento de NaN;
    - tratamiento de outliers;
    - alineación temporal energía-meteorología;
    - feature engineering;
    - escalado.

Estas operaciones se realizarán posteriormente en preprocessing/.
"""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from data.energy_loader import load_energy_data
from data.weather_downloader import download_weather_data
from data.weather_loader import load_weather_data


# =============================================================================
# EXCEPCIONES
# =============================================================================


class DataBuilderError(RuntimeError):
    """
    Error general producido durante la construcción/carga de datos.
    """

    pass


# =============================================================================
# INFORMACIÓN DE LOS DATOS
# =============================================================================


def _build_dataframe_info(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Genera información básica sobre un DataFrame.

    Esta información será útil posteriormente para:

        - logs;
        - API;
        - reproducibilidad;
        - debugging;
        - reportes;
        - interfaz web.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame a describir.

    Returns
    -------
    dict
        Información básica del dataset.
    """

    if df.empty:

        return {
            "rows": 0,
            "columns": 0,
            "start": None,
            "end": None,
            "column_names": [],
            "nan_count": 0,
            "duplicated_timestamps": 0,
        }

    return {
        "rows": int(len(df)),

        "columns": int(
            len(df.columns)
        ),

        "start": df.index.min(),

        "end": df.index.max(),

        "column_names": list(
            df.columns
        ),

        "nan_count": int(
            df.isna().sum().sum()
        ),

        "duplicated_timestamps": int(
            df.index.duplicated(
                keep=False
            ).sum()
        ),
    }


# =============================================================================
# CARGA DE DATOS CRUDOS
# =============================================================================


def load_raw_data(
    config: Mapping[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Carga las fuentes de datos necesarias para el pipeline.

    Parameters
    ----------
    config : Mapping
        Configuración completa del proyecto.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]

        (
            energy_dataframe,
            weather_dataframe
        )

    Importante
    ----------
    Los DataFrames todavía están en resolución nativa:

        energía:
            normalmente 15 minutos

        meteorología:
            normalmente 1 hora

    Por lo tanto, NO deben unirse todavía.

    La alineación temporal se realizará posteriormente en:

        preprocessing/alignment.py
    """

    print()
    print("#" * 70)
    print("BLOQUE DE DATOS")
    print("#" * 70)

    # -------------------------------------------------------------------------
    # Configuración meteorológica
    # -------------------------------------------------------------------------

    weather_config = config["data"]["weather"]

    download_weather = weather_config[
        "download"
    ]

    # -------------------------------------------------------------------------
    # Descarga meteorológica opcional
    # -------------------------------------------------------------------------

    if download_weather:

        print()
        print(
            "Descarga meteorológica habilitada."
        )

        download_weather_data(
            config
        )

    else:

        print()
        print(
            "Descarga meteorológica deshabilitada."
        )

        print(
            "Se utilizarán los archivos locales existentes."
        )

    # -------------------------------------------------------------------------
    # Energía
    # -------------------------------------------------------------------------

    try:

        energy_df = load_energy_data(
            config
        )

    except Exception as exc:

        raise DataBuilderError(
            "Error durante la carga de los datos eléctricos."
        ) from exc

    # -------------------------------------------------------------------------
    # Meteorología
    # -------------------------------------------------------------------------

    try:

        weather_df = load_weather_data(
            config
        )

    except Exception as exc:

        raise DataBuilderError(
            "Error durante la carga de los datos meteorológicos."
        ) from exc

    # -------------------------------------------------------------------------
    # Verificaciones mínimas
    # -------------------------------------------------------------------------

    if energy_df.empty:

        raise DataBuilderError(
            "El DataFrame de energía está vacío."
        )

    if weather_df.empty:

        raise DataBuilderError(
            "El DataFrame meteorológico está vacío."
        )

    if not isinstance(
        energy_df.index,
        pd.DatetimeIndex,
    ):

        raise DataBuilderError(
            "El DataFrame de energía no posee "
            "un DatetimeIndex."
        )

    if not isinstance(
        weather_df.index,
        pd.DatetimeIndex,
    ):

        raise DataBuilderError(
            "El DataFrame meteorológico no posee "
            "un DatetimeIndex."
        )

    # -------------------------------------------------------------------------
    # Resumen
    # -------------------------------------------------------------------------

    energy_info = _build_dataframe_info(
        energy_df
    )

    weather_info = _build_dataframe_info(
        weather_df
    )

    print()
    print("=" * 70)
    print("RESUMEN DE DATOS CRUDOS")
    print("=" * 70)

    print()
    print("ENERGÍA")

    print(
        f"  Filas:       {energy_info['rows']}"
    )

    print(
        f"  Columnas:    {energy_info['columns']}"
    )

    print(
        f"  Desde:       {energy_info['start']}"
    )

    print(
        f"  Hasta:       {energy_info['end']}"
    )

    print(
        f"  NaN totales: {energy_info['nan_count']}"
    )

    print(
        "  Duplicados:  "
        f"{energy_info['duplicated_timestamps']}"
    )

    print()
    print("METEOROLOGÍA")

    print(
        f"  Filas:       {weather_info['rows']}"
    )

    print(
        f"  Columnas:    {weather_info['columns']}"
    )

    print(
        f"  Desde:       {weather_info['start']}"
    )

    print(
        f"  Hasta:       {weather_info['end']}"
    )

    print(
        f"  NaN totales: {weather_info['nan_count']}"
    )

    print(
        "  Duplicados:  "
        f"{weather_info['duplicated_timestamps']}"
    )

    return (
        energy_df,
        weather_df,
    )


# =============================================================================
# CARGA DIRECTA EN PIPELINECONTEXT
# =============================================================================


def load_data_into_context(
    context: Any,
) -> None:
    """
    Carga los datos crudos directamente dentro de PipelineContext.

    Esta función constituye el puente entre:

        pipeline/

    y:

        data/

    Parameters
    ----------
    context
        PipelineContext de la ejecución actual.

    Modifica
    --------
    context.data

    agregando:

        context.data["energy_raw"]
        context.data["weather_raw"]

    También agrega información descriptiva en:

        context.metadata["raw_data"]

    Notes
    -----
    Se utiliza Any en el tipo de context intencionalmente para evitar una
    dependencia circular:

        pipeline -> data -> pipeline

    El objeto recibido debe exponer:

        context.config
        context.data
        context.metadata
    """

    energy_df, weather_df = load_raw_data(
        context.config
    )

    # -------------------------------------------------------------------------
    # Guardar DataFrames
    # -------------------------------------------------------------------------

    context.data[
        "energy_raw"
    ] = energy_df

    context.data[
        "weather_raw"
    ] = weather_df

    # -------------------------------------------------------------------------
    # Guardar metadata
    # -------------------------------------------------------------------------

    context.metadata[
        "raw_data"
    ] = {
        "energy": _build_dataframe_info(
            energy_df
        ),

        "weather": _build_dataframe_info(
            weather_df
        ),
    }