"""
config/loader.py

Carga y construcción de la configuración general de LoadForecast_API.

Responsabilidades de este módulo
--------------------------------
1. Leer el archivo de configuración proporcionado por el usuario.
2. Soportar archivos YAML y JSON.
3. Combinar la configuración del usuario con los valores definidos en
   config/defaults.py.
4. Resolver rutas relativas respecto del directorio raíz del proyecto.
5. Devolver una única configuración que será utilizada por todo el pipeline.

Este módulo NO valida en profundidad la configuración.

La validación de:
    - fechas,
    - proporciones train/validation/test,
    - nombres de modelos,
    - métodos de preprocesamiento,
    - parámetros PCA,
    - métricas,
    - etc.

se realizará posteriormente en:

    config/validator.py

Flujo esperado
--------------

config.yaml
    ↓
load_config()
    ↓
defaults.py + configuración del usuario
    ↓
validator.py
    ↓
pipeline
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

from config.defaults import get_default_config


# =============================================================================
# 1. TIPOS Y CONSTANTES
# =============================================================================

ConfigDict = Dict[str, Any]

SUPPORTED_CONFIG_EXTENSIONS = {
    ".yaml",
    ".yml",
    ".json",
}


# =============================================================================
# 2. LECTURA DE ARCHIVOS
# =============================================================================


def _read_yaml(path: Path) -> ConfigDict:
    """
    Lee un archivo YAML y devuelve su contenido como diccionario.

    Parameters
    ----------
    path : pathlib.Path
        Ruta al archivo YAML.

    Returns
    -------
    dict
        Configuración contenida en el archivo.

    Raises
    ------
    ValueError
        Si el contenido YAML no tiene como raíz un diccionario.
    """

    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ValueError(
            f"No se pudo interpretar el archivo YAML:\n"
            f"  {path}\n\n"
            f"Revise la sintaxis del archivo."
        ) from exc

    # Un YAML completamente vacío produce None.
    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(
            f"El archivo de configuración debe contener un diccionario "
            f"en su nivel principal.\n"
            f"Archivo recibido: {path}"
        )

    return data


def _read_json(path: Path) -> ConfigDict:
    """
    Lee un archivo JSON y devuelve su contenido como diccionario.

    Parameters
    ----------
    path : pathlib.Path
        Ruta al archivo JSON.

    Returns
    -------
    dict
        Configuración contenida en el archivo.

    Raises
    ------
    ValueError
        Si el JSON no es válido o si su raíz no es un diccionario.
    """

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"No se pudo interpretar el archivo JSON:\n"
            f"  {path}\n\n"
            f"Revise la sintaxis del archivo."
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"El archivo de configuración debe contener un objeto JSON "
            f"en su nivel principal.\n"
            f"Archivo recibido: {path}"
        )

    return data


def _read_config_file(path: Path) -> ConfigDict:
    """
    Selecciona automáticamente el lector según la extensión del archivo.

    Actualmente se soportan:

        .yaml
        .yml
        .json

    Parameters
    ----------
    path : pathlib.Path
        Archivo de configuración.

    Returns
    -------
    dict
        Configuración leída.
    """

    extension = path.suffix.lower()

    if extension not in SUPPORTED_CONFIG_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_CONFIG_EXTENSIONS))

        raise ValueError(
            f"Formato de configuración no soportado: '{extension}'.\n"
            f"Formatos disponibles: {supported}"
        )

    if extension in {".yaml", ".yml"}:
        return _read_yaml(path)

    return _read_json(path)


# =============================================================================
# 3. COMBINACIÓN RECURSIVA DE CONFIGURACIONES
# =============================================================================


def deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> ConfigDict:
    """
    Combina recursivamente dos diccionarios.

    Los valores de ``override`` tienen prioridad sobre los valores de ``base``.

    Esto permite utilizar:

        defaults.py
            +
        config.yaml

    sin tener que repetir todos los parámetros en cada archivo de
    configuración.

    Ejemplo
    -------

    base = {
        "models": {
            "base": {
                "epochs": 100,
                "batch_size": 32,
            }
        }
    }

    override = {
        "models": {
            "base": {
                "epochs": 200
            }
        }
    }

    resultado:

    {
        "models": {
            "base": {
                "epochs": 200,
                "batch_size": 32,
            }
        }
    }

    Es decir:

        epochs      -> reemplazado por el usuario
        batch_size  -> conservado desde defaults

    Parameters
    ----------
    base : Mapping
        Configuración base.

    override : Mapping
        Configuración que tiene prioridad.

    Returns
    -------
    dict
        Nueva configuración combinada.

    Notes
    -----
    La función no modifica ninguno de los diccionarios originales.
    """

    result: ConfigDict = deepcopy(dict(base))

    for key, override_value in override.items():

        # Si ambos valores son diccionarios, continuamos combinando
        # recursivamente sus contenidos.
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(override_value, Mapping)
        ):
            result[key] = deep_merge(
                result[key],
                override_value,
            )

        else:
            # Para listas, números, strings, booleanos, None, etc.,
            # el valor definido por el usuario reemplaza completamente
            # al valor por defecto.
            result[key] = deepcopy(override_value)

    return result


# =============================================================================
# 4. DIRECTORIO RAÍZ DEL PROYECTO
# =============================================================================


def get_project_root() -> Path:
    """
    Devuelve el directorio raíz de LoadForecast_API.

    Este archivo se encuentra en:

        LoadForecast_API/config/loader.py

    Por lo tanto:

        Path(__file__).resolve().parent

    corresponde a:

        LoadForecast_API/config/

    y:

        Path(__file__).resolve().parent.parent

    corresponde a:

        LoadForecast_API/

    Returns
    -------
    pathlib.Path
        Ruta absoluta al directorio raíz del proyecto.
    """

    return Path(__file__).resolve().parent.parent


# =============================================================================
# 5. RESOLUCIÓN DE RUTAS
# =============================================================================


def _resolve_path(
    value: str | Path,
    project_root: Path,
) -> str:
    """
    Convierte una ruta en ruta absoluta.

    Si la ruta ya es absoluta, se conserva.

    Si es relativa, se interpreta respecto de la raíz del proyecto.

    Ejemplo
    -------

    En config.yaml:

        path: "./Data_Ibarlucea"

    Si el proyecto está en:

        C:/Users/Mariano/Desktop/LoadForecast_API

    el resultado será equivalente a:

        C:/Users/Mariano/Desktop/LoadForecast_API/Data_Ibarlucea

    Esto evita que las rutas dependan del directorio desde el cual
    se ejecutó Python.

    Parameters
    ----------
    value : str | Path
        Ruta original.

    project_root : pathlib.Path
        Directorio raíz del proyecto.

    Returns
    -------
    str
        Ruta absoluta normalizada.
    """

    path = Path(value).expanduser()

    if not path.is_absolute():
        path = project_root / path

    return str(path.resolve())


def resolve_config_paths(
    config: ConfigDict,
    project_root: Path | None = None,
) -> ConfigDict:
    """
    Resuelve las rutas conocidas de la configuración.

    Actualmente:

        data.energy.path
        data.weather.path
        results.output_path

    La función está deliberadamente centralizada para que, si en el futuro
    agregamos nuevas rutas, sólo tengamos que incorporarlas aquí.

    Parameters
    ----------
    config : dict
        Configuración completa.

    project_root : Path, optional
        Directorio raíz del proyecto.

        Si no se especifica, se detecta automáticamente.

    Returns
    -------
    dict
        Copia de la configuración con rutas absolutas.
    """

    result = deepcopy(config)

    if project_root is None:
        project_root = get_project_root()

    project_root = Path(project_root).resolve()

    # -------------------------------------------------------------------------
    # Dataset eléctrico
    # -------------------------------------------------------------------------

    energy_path = (
        result
        .get("data", {})
        .get("energy", {})
        .get("path")
    )

    if energy_path:
        result["data"]["energy"]["path"] = _resolve_path(
            energy_path,
            project_root,
        )

    # -------------------------------------------------------------------------
    # Datos meteorológicos
    # -------------------------------------------------------------------------

    weather_path = (
        result
        .get("data", {})
        .get("weather", {})
        .get("path")
    )

    if weather_path:
        result["data"]["weather"]["path"] = _resolve_path(
            weather_path,
            project_root,
        )

    # -------------------------------------------------------------------------
    # Directorio de resultados
    # -------------------------------------------------------------------------

    output_path = (
        result
        .get("results", {})
        .get("output_path")
    )

    if output_path:
        result["results"]["output_path"] = _resolve_path(
            output_path,
            project_root,
        )

    return result


# =============================================================================
# 6. CARGA PRINCIPAL
# =============================================================================


def load_config(
    config_path: str | Path = "config.yaml",
    *,
    resolve_paths: bool = True,
) -> ConfigDict:
    """
    Carga la configuración completa de LoadForecast_API.

    Esta es la función que debería utilizar normalmente el resto del proyecto.

    Flujo
    -----

    1. Obtiene DEFAULT_CONFIG desde defaults.py.
    2. Lee config.yaml o config.json.
    3. Combina ambas configuraciones.
    4. Resuelve rutas relativas.
    5. Devuelve el diccionario final.

    Parameters
    ----------
    config_path : str | Path
        Ruta al archivo de configuración.

        Por defecto:

            config.yaml

    resolve_paths : bool
        Si True, convierte las rutas conocidas en rutas absolutas.

        Normalmente debe mantenerse en True.

        Puede utilizarse False, por ejemplo, en determinados tests.

    Returns
    -------
    dict
        Configuración completa.

    Raises
    ------
    FileNotFoundError
        Si no existe el archivo de configuración.

    ValueError
        Si el formato o contenido del archivo no puede interpretarse.
    """

    project_root = get_project_root()

    config_path = Path(config_path).expanduser()

    # Si el usuario proporciona una ruta relativa, la interpretamos
    # respecto de la raíz del proyecto y NO respecto del directorio
    # desde el cual se lanzó Python.
    if not config_path.is_absolute():
        config_path = project_root / config_path

    config_path = config_path.resolve()

    # -------------------------------------------------------------------------
    # Verificar existencia
    # -------------------------------------------------------------------------

    if not config_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de configuración:\n"
            f"  {config_path}\n\n"
            f"Verifique que config.yaml exista en la raíz del proyecto "
            f"o proporcione una ruta válida."
        )

    if not config_path.is_file():
        raise ValueError(
            f"La ruta de configuración no corresponde a un archivo:\n"
            f"  {config_path}"
        )

    # -------------------------------------------------------------------------
    # Leer configuración del usuario
    # -------------------------------------------------------------------------

    user_config = _read_config_file(config_path)

    # -------------------------------------------------------------------------
    # Obtener valores por defecto
    # -------------------------------------------------------------------------

    default_config = get_default_config()

    # -------------------------------------------------------------------------
    # Combinar:
    #
    # defaults
    #     ↓
    # config del usuario
    #
    # Los valores del usuario siempre tienen prioridad.
    # -------------------------------------------------------------------------

    config = deep_merge(
        default_config,
        user_config,
    )

    # -------------------------------------------------------------------------
    # Resolver rutas
    # -------------------------------------------------------------------------

    if resolve_paths:
        config = resolve_config_paths(
            config,
            project_root=project_root,
        )

    # Guardamos información interna útil para reproducibilidad.
    #
    # El prefijo "_" indica que no es un parámetro científico del modelo,
    # sino metadata de la configuración.
    config["_meta"] = {
        "config_file": str(config_path),
        "project_root": str(project_root),
    }

    return config


# =============================================================================
# 7. FUNCIÓN AUXILIAR PARA ACCEDER A PARÁMETROS ANIDADOS
# =============================================================================


def get_config_value(
    config: Mapping[str, Any],
    key_path: str,
    default: Any = None,
) -> Any:
    """
    Obtiene un valor anidado utilizando una ruta separada por puntos.

    Ejemplo
    -------

    En lugar de escribir:

        config["models"]["base"]["epochs"]

    se puede escribir:

        get_config_value(
            config,
            "models.base.epochs"
        )

    Parameters
    ----------
    config : Mapping
        Configuración.

    key_path : str
        Ruta separada por puntos.

        Ejemplo:

            "models.base.epochs"

    default : Any
        Valor devuelto si alguna clave no existe.

    Returns
    -------
    Any
        Valor encontrado o ``default``.
    """

    current: Any = config

    for key in key_path.split("."):

        if not isinstance(current, Mapping):
            return default

        if key not in current:
            return default

        current = current[key]

    return current