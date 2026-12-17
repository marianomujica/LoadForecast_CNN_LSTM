"""
data/weather_loader.py

Carga de datos meteorológicos de Load_Forecast_API.

Responsabilidad
---------------
Este módulo se ocupa exclusivamente de leer los archivos meteorológicos
almacenados localmente.

Para el proveedor actual (SMN Argentina):

    - busca archivos datohorarioYYYYMMDD.txt;
    - omite las dos líneas de cabecera;
    - interpreta FECHA y HORA;
    - identifica la estación meteorológica;
    - extrae las variables meteorológicas;
    - convierte las variables a formato numérico;
    - concatena todos los archivos;
    - ordena cronológicamente los datos;
    - aplica el rango temporal meteorológico configurado.

NO realiza:

    - descarga de archivos;
    - interpolación temporal;
    - resampleo a 15 minutos;
    - alineación con los datos eléctricos;
    - imputación de NaN;
    - feature engineering.

Estas operaciones pertenecen a otros módulos.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd


# =============================================================================
# CONSTANTES
# =============================================================================

# Variables disponibles en los archivos horarios del SMN que utiliza
# actualmente el proyecto.
SMN_NUMERIC_COLUMNS = (
    "TEMP",
    "HUM",
    "PNM",
    "DD",
    "FF",
)

# Nombre interno del índice temporal.
DATETIME_COLUMN = "datetime"


# =============================================================================
# EXCEPCIONES
# =============================================================================


class WeatherDataError(RuntimeError):
    """
    Error general relacionado con la lectura de datos meteorológicos.
    """

    pass


# =============================================================================
# UTILIDADES
# =============================================================================


def _normalize_numeric_value(
    value: Any,
) -> Any:
    """
    Normaliza un valor meteorológico antes de convertirlo a número.

    Permite trabajar tanto con:

        25.4

    como con:

        25,4

    Algunos archivos pueden contener valores no numéricos o indicadores
    de dato faltante. Esos casos serán convertidos posteriormente a NaN.

    Importante
    ----------
    Aquí NO se realiza imputación.
    """

    if value is None:
        return value

    return (
        str(value)
        .strip()
        .replace(",", ".")
    )


# =============================================================================
# BÚSQUEDA DE ARCHIVOS
# =============================================================================


def find_weather_files(
    weather_path: str | Path,
) -> list[Path]:
    """
    Localiza los archivos horarios del SMN.

    Se espera el formato:

        datohorarioYYYYMMDD.txt

    Parameters
    ----------
    weather_path : str | Path
        Directorio que contiene los TXT meteorológicos.

    Returns
    -------
    list[Path]
        Archivos ordenados cronológicamente.

    Raises
    ------
    FileNotFoundError
        Si el directorio no existe o no contiene archivos compatibles.
    """

    path = Path(weather_path)

    if not path.exists():
        raise FileNotFoundError(
            f"No existe el directorio meteorológico:\n{path}"
        )

    if not path.is_dir():
        raise NotADirectoryError(
            f"La ruta meteorológica no es un directorio:\n{path}"
        )

    files = sorted(
        path.glob("datohorario*.txt")
    )

    if not files:
        raise FileNotFoundError(
            "No se encontraron archivos meteorológicos "
            f"'datohorario*.txt' en:\n{path}"
        )

    return files


# =============================================================================
# LECTURA DE UN ARCHIVO SMN
# =============================================================================


def read_smn_file(
    filepath: str | Path,
    station_filter: str = "ROSARIO",
) -> pd.DataFrame:
    """
    Lee un archivo horario individual del SMN.

    Parameters
    ----------
    filepath : str | Path
        Archivo datohorarioYYYYMMDD.txt.

    station_filter : str
        Texto utilizado para identificar la estación meteorológica.

        Por defecto:
            "ROSARIO"

        Esto reproduce el comportamiento del modelo original.

    Returns
    -------
    pandas.DataFrame
        Datos meteorológicos válidos encontrados en el archivo.

        Columnas:

            datetime
            TEMP
            HUM
            PNM
            DD
            FF

    Notes
    -----
    El formato original del SMN contiene dos líneas iniciales que no
    corresponden a observaciones meteorológicas. Se omiten antes de procesar
    el archivo.
    """

    filepath = Path(filepath)

    try:

        with filepath.open(
            "r",
            encoding="latin-1",
        ) as file:

            lines = file.readlines()

    except Exception as exc:

        raise WeatherDataError(
            f"No se pudo leer el archivo meteorológico:\n{filepath}"
        ) from exc

    # -------------------------------------------------------------------------
    # El formato utilizado actualmente por el SMN contiene dos líneas
    # iniciales de cabecera.
    # -------------------------------------------------------------------------

    lines = lines[2:]

    rows: list[dict[str, Any]] = []

    station_filter_upper = (
        station_filter
        .strip()
        .upper()
    )

    for line in lines:

        parts = line.split()

        # La estructura mínima esperada es:
        #
        # FECHA HORA TEMP HUM PNM DD FF NOMBRE...
        #
        if len(parts) < 8:
            continue

        try:

            fecha = parts[0]
            hora = parts[1]

            # El nombre de la estación puede contener espacios.
            nombre = " ".join(
                parts[7:]
            )

            # -------------------------------------------------------------
            # Filtro de estación
            # -------------------------------------------------------------

            if (
                station_filter_upper
                not in nombre.upper()
            ):
                continue

            # -------------------------------------------------------------
            # Timestamp
            # -------------------------------------------------------------
            #
            # Ejemplo:
            #
            # FECHA = 16072024
            # HORA  = 3
            #
            # resultado:
            #
            # 2024-07-16 03:00:00
            #

            timestamp = pd.to_datetime(
                fecha + hora.zfill(2),
                format="%d%m%Y%H",
                errors="raise",
            )

            rows.append(
                {
                    DATETIME_COLUMN: timestamp,
                    "TEMP": _normalize_numeric_value(parts[2]),
                    "HUM": _normalize_numeric_value(parts[3]),
                    "PNM": _normalize_numeric_value(parts[4]),
                    "DD": _normalize_numeric_value(parts[5]),
                    "FF": _normalize_numeric_value(parts[6]),
                }
            )

        except (ValueError, TypeError, IndexError):
            # Una línea individual inválida no debe impedir cargar todos
            # los demás registros del archivo.
            continue

    if not rows:
        # No lo consideramos un error fatal.
        #
        # Puede existir un archivo válido que simplemente no contenga
        # observaciones de la estación seleccionada.
        return pd.DataFrame(
            columns=[
                DATETIME_COLUMN,
                *SMN_NUMERIC_COLUMNS,
            ]
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# CONVERSIÓN NUMÉRICA
# =============================================================================


def _convert_weather_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convierte las variables meteorológicas disponibles a formato numérico.

    Los valores que no puedan convertirse pasan a NaN.

    Importante
    ----------
    Los NaN NO se interpolan aquí.

    Esa responsabilidad corresponde a:

        preprocessing/nan.py
    """

    df = df.copy()

    for column in SMN_NUMERIC_COLUMNS:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    return df


# =============================================================================
# FILTRO TEMPORAL
# =============================================================================


def filter_weather_date_range(
    df: pd.DataFrame,
    start_date: str | None,
    end_date: str | None,
) -> pd.DataFrame:
    """
    Filtra el DataFrame meteorológico al rango solicitado.

    La fecha final se interpreta como día completo.

    Por ejemplo:

        end_date = "2026-04-19"

    incluye todas las observaciones del 19/04/2026.

    Se implementa mediante:

        timestamp < end_date + 1 día
    """

    result = df

    if start_date is not None:

        start = pd.Timestamp(
            start_date
        )

        result = result.loc[
            result.index >= start
        ]

    if end_date is not None:

        end_exclusive = (
            pd.Timestamp(end_date)
            + pd.Timedelta(days=1)
        )

        result = result.loc[
            result.index < end_exclusive
        ]

    return result


# =============================================================================
# CARGA COMPLETA
# =============================================================================


def load_weather_data(
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Carga los datos meteorológicos locales.

    Flujo
    -----

    SMN/
      │
      ├── datohorario20240716.txt
      ├── datohorario20240717.txt
      ├── ...
      │
      ▼
    lectura individual
      │
      ▼
    filtro estación
      │
      ▼
    construcción datetime
      │
      ▼
    concatenación
      │
      ▼
    conversión numérica
      │
      ▼
    orden temporal
      │
      ▼
    filtro temporal
      │
      ▼
    DataFrame meteorológico horario

    Parameters
    ----------
    config : Mapping
        Configuración completa del proyecto.

    Returns
    -------
    pandas.DataFrame
        Datos meteorológicos horarios indexados por datetime.
    """

    weather_config = config["data"]["weather"]

    weather_path = weather_config["path"]

    start_date = weather_config["start_date"]
    end_date = weather_config["end_date"]

    # -------------------------------------------------------------------------
    # Estación
    # -------------------------------------------------------------------------
    #
    # Por ahora config.yaml no necesita obligatoriamente esta entrada.
    #
    # Si no existe:
    #
    #     station: "..."
    #
    # utilizamos "ROSARIO", que reproduce el comportamiento actual.
    #
    # Más adelante podemos incorporar esta opción formalmente a:
    #
    #     config.yaml
    #     defaults.py
    #     validator.py
    #
    # cuando implementemos proveedores meteorológicos.
    #

    station_filter = weather_config[
        "station"
    ]

    # -------------------------------------------------------------------------
    # Archivos
    # -------------------------------------------------------------------------

    files = find_weather_files(
        weather_path
    )

    print()
    print("=" * 70)
    print("CARGANDO DATOS METEOROLÓGICOS")
    print("=" * 70)

    print(
        f"Directorio: {weather_path}"
    )

    print(
        f"Estación/filtro: {station_filter}"
    )

    print(
        f"Archivos encontrados: {len(files)}"
    )

    # -------------------------------------------------------------------------
    # Lectura
    # -------------------------------------------------------------------------

    dataframes: list[pd.DataFrame] = []

    files_without_station_data = 0

    for filepath in files:

        df_file = read_smn_file(
            filepath=filepath,
            station_filter=station_filter,
        )

        if df_file.empty:

            files_without_station_data += 1
            continue

        dataframes.append(
            df_file
        )

    # -------------------------------------------------------------------------
    # Verificación
    # -------------------------------------------------------------------------

    if not dataframes:

        raise WeatherDataError(
            "No se pudieron obtener datos meteorológicos válidos "
            f"para la estación/filtro '{station_filter}'."
        )

    # -------------------------------------------------------------------------
    # Concatenación
    # -------------------------------------------------------------------------

    df = pd.concat(
        dataframes,
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # Conversión numérica
    # -------------------------------------------------------------------------

    df = _convert_weather_columns(
        df
    )

    # -------------------------------------------------------------------------
    # Índice temporal
    # -------------------------------------------------------------------------

    df = (
        df
        .sort_values(DATETIME_COLUMN)
        .set_index(DATETIME_COLUMN)
    )

    df.index.name = DATETIME_COLUMN

    # -------------------------------------------------------------------------
    # Duplicados
    # -------------------------------------------------------------------------

    duplicated_count = int(
        df.index.duplicated(
            keep=False
        ).sum()
    )

    if duplicated_count > 0:

        print(
            "ADVERTENCIA: "
            f"se detectaron {duplicated_count} filas "
            "meteorológicas con timestamps duplicados."
        )

    # -------------------------------------------------------------------------
    # Filtrado temporal
    # -------------------------------------------------------------------------

    rows_before_filter = len(df)

    df = filter_weather_date_range(
        df=df,
        start_date=start_date,
        end_date=end_date,
    )

    rows_after_filter = len(df)

    if df.empty:

        raise WeatherDataError(
            "No quedaron datos meteorológicos después de aplicar "
            "el rango temporal configurado.\n"
            f"Inicio: {start_date}\n"
            f"Fin:    {end_date}"
        )

    # -------------------------------------------------------------------------
    # Información
    # -------------------------------------------------------------------------

    print()
    print(
        f"Archivos sin datos de la estación: "
        f"{files_without_station_data}"
    )

    print(
        f"Filas antes del filtro temporal: "
        f"{rows_before_filter}"
    )

    print(
        f"Filas después del filtro temporal: "
        f"{rows_after_filter}"
    )

    print(
        f"Fecha inicial efectiva: "
        f"{df.index.min()}"
    )

    print(
        f"Fecha final efectiva:   "
        f"{df.index.max()}"
    )

    print(
        f"Shape meteorología nativa: "
        f"{df.shape}"
    )

    print(
        f"Columnas: "
        f"{list(df.columns)}"
    )

    # Cantidad de NaN por variable.
    #
    # Solamente informamos. No corregimos todavía.

    print()
    print("NaN meteorológicos:")

    for column in df.columns:

        nan_count = int(
            df[column].isna().sum()
        )

        print(
            f"  {column}: {nan_count}"
        )

    return df