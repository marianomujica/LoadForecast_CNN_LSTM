"""
data/weather_downloader.py

Descarga de datos meteorológicos para Load_Forecast_API.

Responsabilidad
---------------
Este módulo se ocupa exclusivamente de obtener datos meteorológicos desde
fuentes externas y almacenarlos localmente.

Actualmente se implementa:

    provider = "smn"

correspondiente al Servicio Meteorológico Nacional de Argentina.

NO realiza:

    - lectura/parseo de las observaciones;
    - interpolación;
    - resampleo;
    - imputación;
    - alineación con energía;
    - feature engineering.

La lectura de los archivos descargados pertenece a:

    data/weather_loader.py

Diseño
------
Se utiliza una función de alto nivel:

    download_weather_data(config)

que selecciona el downloader correspondiente al proveedor configurado.

Esto permitirá incorporar en el futuro:

    - otro proveedor meteorológico;
    - una API de pronósticos;
    - archivos meteorológicos propios;

sin modificar el resto del pipeline.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import requests


# =============================================================================
# CONSTANTES
# =============================================================================

SMN_BASE_URL = (
    "https://ssl.smn.gob.ar/dpd/descarga_opendata.php"
    "?file=observaciones/datohorario"
)

DEFAULT_TIMEOUT_SECONDS = 20

MIN_VALID_FILE_SIZE = 100

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0",
}


# =============================================================================
# EXCEPCIONES
# =============================================================================


class WeatherDownloadError(RuntimeError):
    """
    Error general relacionado con la descarga meteorológica.
    """

    pass


# =============================================================================
# UTILIDADES
# =============================================================================


def _build_smn_url(
    date: pd.Timestamp,
) -> str:
    """
    Construye la URL de descarga del SMN para una fecha.

    Parameters
    ----------
    date : pandas.Timestamp
        Día solicitado.

    Returns
    -------
    str
        URL completa.

    Ejemplo conceptual
    -------------------
    Para:

        2026-04-19

    se construye una solicitud correspondiente a:

        datohorario20260419.txt
    """

    date_string = date.strftime(
        "%Y%m%d"
    )

    return (
        f"{SMN_BASE_URL}"
        f"{date_string}.txt"
    )


def _build_smn_filename(
    date: pd.Timestamp,
) -> str:
    """
    Construye el nombre local del archivo meteorológico.

    Ejemplo
    -------
    2026-04-19
        ->
    datohorario20260419.txt
    """

    date_string = date.strftime(
        "%Y%m%d"
    )

    return (
        f"datohorario{date_string}.txt"
    )


def _existing_file_is_valid(
    filepath: Path,
) -> bool:
    """
    Comprueba si un archivo existente tiene un tamaño mínimo razonable.

    Esto reproduce el criterio utilizado en el modelo original:

        filepath.exists()
        and
        filepath.stat().st_size > 100

    No se intenta interpretar el archivo aquí.

    La validación del contenido pertenece al loader.
    """

    return (
        filepath.exists()
        and filepath.is_file()
        and filepath.stat().st_size > MIN_VALID_FILE_SIZE
    )


# =============================================================================
# DESCARGA DE UN DÍA
# =============================================================================


def download_smn_day(
    date: pd.Timestamp,
    destination_directory: str | Path,
    *,
    skip_existing: bool = True,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """
    Descarga un archivo diario del SMN.

    Parameters
    ----------
    date : pandas.Timestamp
        Fecha a descargar.

    destination_directory : str | Path
        Directorio donde se guardará el archivo.

    skip_existing : bool
        Si True, no vuelve a descargar un archivo existente considerado
        válido.

    timeout : int
        Tiempo máximo de espera de la solicitud HTTP, en segundos.

    Returns
    -------
    str
        Estado de la operación.

        Posibles valores:

            "downloaded"
            "skipped"
            "unavailable"
            "error"

    Notes
    -----
    Esta función no detiene necesariamente todo el proceso si un único día
    no puede descargarse. El resumen completo se genera posteriormente.
    """

    destination_directory = Path(
        destination_directory
    )

    destination_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = _build_smn_filename(
        date
    )

    filepath = (
        destination_directory
        / filename
    )

    # -------------------------------------------------------------------------
    # Archivo ya existente
    # -------------------------------------------------------------------------

    if (
        skip_existing
        and _existing_file_is_valid(filepath)
    ):
        return "skipped"

    # -------------------------------------------------------------------------
    # Construcción de URL
    # -------------------------------------------------------------------------

    url = _build_smn_url(
        date
    )

    # -------------------------------------------------------------------------
    # Solicitud HTTP
    # -------------------------------------------------------------------------

    try:

        response = requests.get(
            url,
            headers=DEFAULT_HEADERS,
            timeout=timeout,
        )

    except requests.RequestException as exc:

        print(
            f"  ERROR {date.date()}: {exc}"
        )

        return "error"

    # -------------------------------------------------------------------------
    # Validación básica
    # -------------------------------------------------------------------------

    if (
        response.status_code != 200
        or len(response.content) <= MIN_VALID_FILE_SIZE
    ):

        return "unavailable"

    # -------------------------------------------------------------------------
    # Escritura
    # -------------------------------------------------------------------------

    try:

        filepath.write_bytes(
            response.content
        )

    except OSError as exc:

        print(
            f"  ERROR escribiendo {filepath.name}: {exc}"
        )

        return "error"

    return "downloaded"


# =============================================================================
# DESCARGA DE RANGO SMN
# =============================================================================


def download_smn_data(
    config: Mapping[str, Any],
) -> dict[str, int]:
    """
    Descarga los archivos diarios del SMN dentro del rango configurado.

    Utiliza:

        data.weather.path
        data.weather.start_date
        data.weather.end_date
        data.weather.skip_existing

    Parameters
    ----------
    config : Mapping
        Configuración completa del proyecto.

    Returns
    -------
    dict[str, int]
        Resumen de descarga.

    Ejemplo:

        {
            "downloaded": 10,
            "skipped": 620,
            "unavailable": 1,
            "error": 0,
        }
    """

    weather_config = config["data"]["weather"]

    weather_path = Path(
        weather_config["path"]
    )

    start_date = pd.Timestamp(
        weather_config["start_date"]
    )

    end_date = pd.Timestamp(
        weather_config["end_date"]
    )

    skip_existing = weather_config[
        "skip_existing"
    ]

    # -------------------------------------------------------------------------
    # Crear directorio si todavía no existe
    # -------------------------------------------------------------------------

    weather_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 70)
    print("DESCARGANDO DATOS METEOROLÓGICOS - SMN")
    print("=" * 70)

    print(
        f"Directorio destino: {weather_path}"
    )

    print(
        f"Fecha inicial: {start_date.date()}"
    )

    print(
        f"Fecha final:   {end_date.date()}"
    )

    print(
        f"Saltar existentes: {skip_existing}"
    )

    # -------------------------------------------------------------------------
    # Contadores
    # -------------------------------------------------------------------------

    counts = {
        "downloaded": 0,
        "skipped": 0,
        "unavailable": 0,
        "error": 0,
    }

    # -------------------------------------------------------------------------
    # Recorrer día por día
    # -------------------------------------------------------------------------

    current_date = start_date

    while current_date <= end_date:

        status = download_smn_day(
            date=current_date,
            destination_directory=weather_path,
            skip_existing=skip_existing,
        )

        counts[status] += 1

        # Mostramos únicamente operaciones relevantes para evitar cientos
        # de líneas cuando la mayoría de los archivos ya existe.

        if status == "downloaded":

            print(
                "  Descargado:",
                _build_smn_filename(current_date),
            )

        elif status == "unavailable":

            print(
                "  No disponible:",
                _build_smn_filename(current_date),
            )

        elif status == "error":

            print(
                "  Error:",
                _build_smn_filename(current_date),
            )

        current_date += timedelta(
            days=1
        )

    # -------------------------------------------------------------------------
    # Resumen
    # -------------------------------------------------------------------------

    print()
    print("Resumen descarga SMN:")

    print(
        f"  Descargados:   {counts['downloaded']}"
    )

    print(
        f"  Existentes:    {counts['skipped']}"
    )

    print(
        f"  No disponibles:{counts['unavailable']}"
    )

    print(
        f"  Errores:       {counts['error']}"
    )

    return counts


# =============================================================================
# SELECTOR DE PROVEEDOR
# =============================================================================


def download_weather_data(
    config: Mapping[str, Any],
) -> dict[str, int]:
    """
    Punto de entrada general para descarga meteorológica.

    Selecciona el downloader correspondiente según:

        data.weather.provider

    Actualmente soportado:

        smn

    En el futuro podrán incorporarse otros proveedores sin modificar
    PipelineRunner ni data_builder.py.

    Parameters
    ----------
    config : Mapping
        Configuración completa del proyecto.

    Returns
    -------
    dict[str, int]
        Resumen de la descarga.
    """

    weather_config = config["data"]["weather"]

    provider = (
        weather_config["provider"]
        .strip()
        .lower()
    )

    if provider == "smn":

        return download_smn_data(
            config
        )

    raise WeatherDownloadError(
        "Proveedor meteorológico no soportado para descarga: "
        f"{provider!r}"
    )