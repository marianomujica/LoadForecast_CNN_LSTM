"""
config

Paquete encargado de la configuración general de Load_Forecast_API.

Este paquete centraliza:

- Los valores por defecto de la aplicación.
- La lectura de archivos YAML y JSON.
- La combinación entre configuración por defecto y configuración del usuario.
- La resolución de rutas del proyecto.
- La validación de parámetros antes de ejecutar el pipeline.

Uso recomendado
---------------
El resto del proyecto puede cargar y validar la configuración mediante:

    from config import load_config, validate_config

    config = load_config("config.yaml")
    validate_config(config)

También puede utilizarse:

    from config import load_and_validate_config

    config = load_and_validate_config("config.yaml")

Esta última forma será la recomendada para el pipeline principal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from config.defaults import (
    DEFAULT_CONFIG,
    DEFAULT_SEED,
    PROJECT_NAME,
    SUPPORTED_BASE_LOSSES,
    SUPPORTED_BASE_MODELS,
    SUPPORTED_CORRELATION_METHODS,
    SUPPORTED_DEVICES,
    SUPPORTED_EXECUTION_MODES,
    SUPPORTED_NAN_METHODS,
    SUPPORTED_OUTLIER_METHODS,
    SUPPORTED_RESIDUAL_LOSSES,
    SUPPORTED_RESIDUAL_MODELS,
    SUPPORTED_RESOLUTIONS,
    SUPPORTED_SCALING_METHODS,
    SUPPORTED_ZERO_METHODS,
    get_default_config,
    get_pandas_frequency,
    get_resolution_info,
    get_steps_per_day,
)

from config.loader import (
    get_config_value,
    get_project_root,
    load_config,
)

from config.validator import (
    ConfigValidationError,
    validate_config,
    validate_config_verbose,
)


# =============================================================================
# INTERFAZ PÚBLICA DEL PAQUETE
# =============================================================================
#
# __all__ define qué elementos consideramos parte de la interfaz pública
# de "config".
#
# Esto ayuda a evitar que otros módulos dependan accidentalmente de funciones
# internas de loader.py, validator.py o defaults.py.
#

__all__ = [

    # -------------------------------------------------------------------------
    # Funciones principales
    # -------------------------------------------------------------------------

    "load_config",
    "validate_config",
    "validate_config_verbose",
    "load_and_validate_config",

    # -------------------------------------------------------------------------
    # Utilidades de configuración
    # -------------------------------------------------------------------------

    "get_config_value",
    "get_project_root",
    "get_default_config",

    # -------------------------------------------------------------------------
    # Utilidades de resolución temporal
    # -------------------------------------------------------------------------

    "get_resolution_info",
    "get_steps_per_day",
    "get_pandas_frequency",

    # -------------------------------------------------------------------------
    # Excepciones
    # -------------------------------------------------------------------------

    "ConfigValidationError",

    # -------------------------------------------------------------------------
    # Constantes generales
    # -------------------------------------------------------------------------

    "PROJECT_NAME",
    "DEFAULT_SEED",
    "DEFAULT_CONFIG",

    # -------------------------------------------------------------------------
    # Opciones soportadas
    # -------------------------------------------------------------------------

    "SUPPORTED_RESOLUTIONS",
    "SUPPORTED_EXECUTION_MODES",
    "SUPPORTED_DEVICES",

    "SUPPORTED_ZERO_METHODS",
    "SUPPORTED_NAN_METHODS",
    "SUPPORTED_OUTLIER_METHODS",
    "SUPPORTED_SCALING_METHODS",

    "SUPPORTED_BASE_MODELS",
    "SUPPORTED_RESIDUAL_MODELS",

    "SUPPORTED_BASE_LOSSES",
    "SUPPORTED_RESIDUAL_LOSSES",

    "SUPPORTED_CORRELATION_METHODS",
]


# =============================================================================
# FUNCIÓN PRINCIPAL DE CONVENIENCIA
# =============================================================================


def load_and_validate_config(
    config_path: str | Path = "config.yaml",
    *,
    resolve_paths: bool = True,
) -> Dict[str, Any]:
    """
    Carga y valida la configuración completa del proyecto.

    Esta función combina las dos operaciones que normalmente deben realizarse
    antes de iniciar cualquier pipeline:

        1. load_config()
        2. validate_config()

    Parameters
    ----------
    config_path : str | Path
        Ruta al archivo YAML o JSON de configuración.

        Por defecto:
            config.yaml

    resolve_paths : bool
        Si es True, las rutas relativas se convierten en rutas absolutas
        respecto de la raíz del proyecto.

    Returns
    -------
    dict
        Configuración completa y validada.

    Raises
    ------
    FileNotFoundError
        Si el archivo de configuración no existe.

    ConfigValidationError
        Si alguno de los parámetros no cumple las reglas definidas
        por el proyecto.

    Examples
    --------
    Uso normal:

        from config import load_and_validate_config

        config = load_and_validate_config()

    Especificando otro archivo:

        config = load_and_validate_config(
            "experiments/config_pca.yaml"
        )
    """

    config = load_config(
        config_path=config_path,
        resolve_paths=resolve_paths,
    )

    validate_config(config)

    return config