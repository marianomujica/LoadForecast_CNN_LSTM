"""
data

Paquete encargado de la adquisición y carga de las fuentes de datos
utilizadas por Load_Forecast_API.

Responsabilidades
-----------------
Actualmente este paquete gestiona:

    - carga de datos eléctricos;
    - carga de datos meteorológicos;
    - descarga opcional de datos meteorológicos;
    - coordinación de las fuentes de datos crudos.

Los datos entregados por este paquete todavía NO han pasado por:

    - imputación;
    - tratamiento de ceros;
    - corrección de outliers;
    - resampleo;
    - alineación temporal;
    - escalado;
    - feature engineering.

Estas responsabilidades pertenecen a preprocessing/ y features/.
"""

from __future__ import annotations

from data.data_builder import (
    DataBuilderError,
    load_data_into_context,
    load_raw_data,
)

from data.energy_loader import (
    EnergyDataError,
    find_energy_files,
    load_energy_data,
    read_energy_file,
)

from data.weather_downloader import (
    WeatherDownloadError,
    download_smn_data,
    download_smn_day,
    download_weather_data,
)

from data.weather_loader import (
    WeatherDataError,
    find_weather_files,
    load_weather_data,
    read_smn_file,
)


__all__ = [
    # Coordinador
    "DataBuilderError",
    "load_raw_data",
    "load_data_into_context",

    # Energía
    "EnergyDataError",
    "find_energy_files",
    "read_energy_file",
    "load_energy_data",

    # Meteorología
    "WeatherDataError",
    "find_weather_files",
    "read_smn_file",
    "load_weather_data",

    # Descarga meteorológica
    "WeatherDownloadError",
    "download_smn_day",
    "download_smn_data",
    "download_weather_data",
]