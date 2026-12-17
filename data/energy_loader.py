"""
data/energy_loader.py

Carga de datos eléctricos de Load_Forecast_API.

Responsabilidad
---------------
Este módulo se ocupa exclusivamente de:

    - localizar los archivos CSV de energía;
    - ordenarlos cronológicamente;
    - leerlos;
    - normalizar nombres de columnas conocidos;
    - interpretar la columna temporal;
    - convertir las variables energéticas a valores numéricos;
    - concatenar los archivos;
    - ordenar cronológicamente el resultado;
    - aplicar el rango temporal solicitado para el dataset.

NO realiza:

    - imputación de ceros;
    - imputación de NaN;
    - eliminación/corrección de outliers;
    - resampleo 15 min -> 1 h;
    - escalado;
    - feature engineering.

Estas operaciones pertenecen a módulos posteriores.

Los datos se mantienen inicialmente en su resolución nativa.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


# =============================================================================
# CONSTANTES
# =============================================================================

# Nombre de la columna temporal de los archivos originales.
DATE_COLUMN = "Fecha"


# Columnas energéticas conocidas del dataset original.
#
# El target configurable se agrega posteriormente, ya que puede coincidir
# con "Potencia Activa" o cambiar en futuros datasets.
DEFAULT_ENERGY_COLUMNS = (
    "Energía Activa",
    "Energía Reactiva",
)


# =============================================================================
# EXCEPCIONES
# =============================================================================


class EnergyDataError(RuntimeError):
    """
    Error general relacionado con la lectura de datos eléctricos.
    """

    pass


# =============================================================================
# NORMALIZACIÓN DE COLUMNAS
# =============================================================================


def _normalize_column_names(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normaliza nombres de columnas conocidos que pueden aparecer dañados
    por problemas de codificación.

    La implementación original contemplaba explícitamente:

        ï»¿Fecha
        EnergÃ­a Activa
        EnergÃ­a Reactiva

    Se mantiene esa compatibilidad.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame recién leído.

    Returns
    -------
    pandas.DataFrame
        DataFrame con nombres normalizados.
    """

    rename_map = {
        "ï»¿Fecha": "Fecha",
        "\ufeffFecha": "Fecha",
        "EnergÃ­a Activa": "Energía Activa",
        "EnergÃ­a Reactiva": "Energía Reactiva",
    }

    df = df.rename(columns=rename_map)

    # También eliminamos espacios accidentales al comienzo/final del nombre.
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    return df


# =============================================================================
# ORDEN DE ARCHIVOS
# =============================================================================


def _extract_year_month(
    filepath: Path,
) -> tuple[int, int]:
    """
    Extrae año y mes desde archivos con formato:

        YYYY_MM.csv

    Ejemplos
    --------
        2024_07.csv -> (2024, 7)
        2026_04.csv -> (2026, 4)

    Raises
    ------
    EnergyDataError
        Si el archivo no respeta el formato esperado.
    """

    match = re.fullmatch(
        r"(\d{4})_(\d{1,2})\.csv",
        filepath.name,
        flags=re.IGNORECASE,
    )

    if match is None:
        raise EnergyDataError(
            "Nombre de archivo de energía no reconocido: "
            f"'{filepath.name}'.\n"
            "Se esperaba el formato YYYY_MM.csv."
        )

    year = int(match.group(1))
    month = int(match.group(2))

    if not 1 <= month <= 12:
        raise EnergyDataError(
            f"Mes inválido en el archivo '{filepath.name}': {month}"
        )

    return year, month


def find_energy_files(
    energy_path: str | Path,
) -> list[Path]:
    """
    Localiza y ordena los CSV de energía.

    Parameters
    ----------
    energy_path : str | Path
        Directorio que contiene los archivos.

    Returns
    -------
    list[Path]
        Archivos ordenados por año y mes.

    Raises
    ------
    FileNotFoundError
        Si el directorio no existe o no contiene CSV.

    EnergyDataError
        Si algún CSV no respeta YYYY_MM.csv.
    """

    path = Path(energy_path)

    if not path.exists():
        raise FileNotFoundError(
            f"No existe el directorio de energía:\n{path}"
        )

    if not path.is_dir():
        raise NotADirectoryError(
            f"La ruta de energía no es un directorio:\n{path}"
        )

    files = list(path.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No se encontraron archivos CSV de energía en:\n{path}"
        )

    # Conservamos el criterio cronológico del modelo original.
    files = sorted(
        files,
        key=_extract_year_month,
    )

    return files


# =============================================================================
# CONVERSIÓN NUMÉRICA
# =============================================================================


def _convert_numeric_column(
    series: pd.Series,
) -> pd.Series:
    """
    Convierte una columna energética a formato numérico.

    Los archivos originales pueden utilizar coma como separador decimal:

        "123,45"

    que se transforma en:

        123.45

    Los valores que no puedan convertirse se transforman en NaN.

    Importante
    ----------
    Aquí NO se imputan esos NaN.

    Su tratamiento se realizará posteriormente en preprocessing/nan.py.
    """

    normalized = (
        series
        .astype("string")
        .str.strip()
        .str.replace(",", ".", regex=False)
    )

    return pd.to_numeric(
        normalized,
        errors="coerce",
    )


# =============================================================================
# LECTURA DE UN ARCHIVO
# =============================================================================


def read_energy_file(
    filepath: str | Path,
    target_column: str,
) -> pd.DataFrame:
    """
    Lee un archivo CSV individual de energía.

    Parameters
    ----------
    filepath : str | Path
        Archivo CSV.

    target_column : str
        Nombre de la variable objetivo configurada.

    Returns
    -------
    pandas.DataFrame
        Datos del archivo con Fecha como columna datetime.

    Raises
    ------
    EnergyDataError
        Si falta la columna Fecha o el target.
    """

    filepath = Path(filepath)

    try:
        df = pd.read_csv(
            filepath,
            sep=";",
            encoding="latin-1",
        )

    except Exception as exc:
        raise EnergyDataError(
            f"No se pudo leer el archivo de energía:\n{filepath}"
        ) from exc

    df = _normalize_column_names(df)

    # -------------------------------------------------------------------------
    # Verificación de Fecha
    # -------------------------------------------------------------------------

    if DATE_COLUMN not in df.columns:
        raise EnergyDataError(
            f"El archivo '{filepath.name}' no contiene "
            f"la columna obligatoria '{DATE_COLUMN}'.\n"
            f"Columnas encontradas: {list(df.columns)}"
        )

    # -------------------------------------------------------------------------
    # Verificación del target
    # -------------------------------------------------------------------------

    if target_column not in df.columns:
        raise EnergyDataError(
            f"El archivo '{filepath.name}' no contiene "
            f"el target configurado '{target_column}'.\n"
            f"Columnas encontradas: {list(df.columns)}"
        )

    # -------------------------------------------------------------------------
    # Conversión temporal
    # -------------------------------------------------------------------------
    #
    # El dataset original utiliza día antes que mes.
    #
    # errors="coerce" nos permite detectar explícitamente fechas inválidas.
    #

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        dayfirst=True,
        errors="coerce",
    )

    invalid_dates = int(
        df[DATE_COLUMN].isna().sum()
    )

    if invalid_dates > 0:
        raise EnergyDataError(
            f"Se encontraron {invalid_dates} fechas inválidas "
            f"en '{filepath.name}'."
        )

    # -------------------------------------------------------------------------
    # Conversión de variables energéticas
    # -------------------------------------------------------------------------

    numeric_columns = set(DEFAULT_ENERGY_COLUMNS)

    numeric_columns.add(target_column)

    for column in numeric_columns:

        if column in df.columns:
            df[column] = _convert_numeric_column(
                df[column]
            )

    return df


# =============================================================================
# RANGO TEMPORAL
# =============================================================================


def filter_energy_date_range(
    df: pd.DataFrame,
    start_date: str | None,
    end_date: str | None,
) -> pd.DataFrame:
    """
    Filtra los datos eléctricos al rango temporal solicitado.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame indexado temporalmente.

    start_date : str | None
        Fecha inicial YYYY-MM-DD.

    end_date : str | None
        Fecha final YYYY-MM-DD.

    Returns
    -------
    pandas.DataFrame
        Datos filtrados.

    Notes
    -----
    La fecha final se interpreta como el DÍA COMPLETO.

    Por ejemplo:

        end_date = "2026-04-19"

    incluye:

        2026-04-19 00:00
        ...
        2026-04-19 23:45

    para datos de 15 minutos.

    Para evitar depender de la resolución, se implementa como:

        timestamp < end_date + 1 día
    """

    result = df

    if start_date is not None:

        start = pd.Timestamp(start_date)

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


def load_energy_data(
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Carga todos los archivos de energía configurados.

    Flujo
    -----

    Data_Ibarlucea/
        │
        ├── 2024_07.csv
        ├── 2024_08.csv
        ├── ...
        └── 2026_04.csv
                │
                ▼
        lectura individual
                │
                ▼
          concatenación
                │
                ▼
        orden cronológico
                │
                ▼
        índice = Fecha
                │
                ▼
        filtro dataset_start/end
                │
                ▼
        DataFrame nativo

    Parameters
    ----------
    config : Mapping
        Configuración completa del proyecto.

    Returns
    -------
    pandas.DataFrame
        Datos eléctricos ordenados e indexados por Fecha.

    Important
    ---------
    Este módulo NO modifica:

        ceros
        NaN
        outliers

    y NO realiza todavía:

        resample("1h")

    Esas operaciones se realizan en preprocessing.
    """

    energy_config = config["data"]["energy"]
    dataset_config = config["data"]["dataset"]

    energy_path = energy_config["path"]
    target_column = energy_config["target_column"]

    # -------------------------------------------------------------------------
    # Localizar archivos
    # -------------------------------------------------------------------------

    files = find_energy_files(
        energy_path
    )

    print()
    print("=" * 70)
    print("CARGANDO DATOS DE ENERGÍA")
    print("=" * 70)

    print(
        f"Directorio: {energy_path}"
    )

    print(
        f"Archivos encontrados: {len(files)}"
    )

    # -------------------------------------------------------------------------
    # Leer archivos
    # -------------------------------------------------------------------------

    dataframes: list[pd.DataFrame] = []

    for filepath in files:

        print(
            f"  Leyendo: {filepath.name}"
        )

        df_file = read_energy_file(
            filepath=filepath,
            target_column=target_column,
        )

        dataframes.append(
            df_file
        )

    # -------------------------------------------------------------------------
    # Concatenar
    # -------------------------------------------------------------------------

    df = pd.concat(
        dataframes,
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # Orden temporal
    # -------------------------------------------------------------------------

    df = (
        df
        .sort_values(DATE_COLUMN)
        .set_index(DATE_COLUMN)
    )

    df.index.name = DATE_COLUMN

    # -------------------------------------------------------------------------
    # Duplicados temporales
    # -------------------------------------------------------------------------
    #
    # No los eliminamos silenciosamente.
    #
    # El script original no realizaba una eliminación explícita de
    # timestamps duplicados. Por lo tanto, para preservar trazabilidad,
    # solamente informamos su existencia.
    #
    # La política definitiva de tratamiento se implementará en
    # preprocessing/alignment.py.
    #

    duplicated_count = int(
        df.index.duplicated(
            keep=False
        ).sum()
    )

    if duplicated_count > 0:
        print(
            "ADVERTENCIA: "
            f"se detectaron {duplicated_count} filas "
            "con timestamps duplicados."
        )

    # -------------------------------------------------------------------------
    # Mantener columnas numéricas
    # -------------------------------------------------------------------------
    #
    # Esto reproduce el comportamiento del código original:
    #
    #     df.select_dtypes(include=["number"])
    #

    df = df.select_dtypes(
        include=["number"]
    )

    # -------------------------------------------------------------------------
    # Aplicar rango temporal del dataset
    # -------------------------------------------------------------------------

    rows_before_filter = len(df)

    df = filter_energy_date_range(
        df=df,
        start_date=dataset_config["start_date"],
        end_date=dataset_config["end_date"],
    )

    rows_after_filter = len(df)

    if df.empty:
        raise EnergyDataError(
            "No quedaron datos eléctricos después de aplicar "
            "el rango temporal configurado.\n"
            f"Inicio: {dataset_config['start_date']}\n"
            f"Fin:    {dataset_config['end_date']}"
        )

    # -------------------------------------------------------------------------
    # Información básica
    # -------------------------------------------------------------------------

    print()
    print(
        f"Filas antes del filtro temporal: {rows_before_filter}"
    )

    print(
        f"Filas después del filtro temporal: {rows_after_filter}"
    )

    print(
        f"Fecha inicial efectiva: {df.index.min()}"
    )

    print(
        f"Fecha final efectiva:   {df.index.max()}"
    )

    print(
        f"Shape energía nativa: {df.shape}"
    )

    print(
        f"Columnas: {list(df.columns)}"
    )

    return df