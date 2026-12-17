"""
features/feature_selector.py

Selección y clasificación de variables para Load_Forecast_API.

Responsabilidad
---------------
Este módulo determina qué variables del dataset se utilizan como:

    X_historical
        Información disponible dentro de la ventana histórica.

    X_future
        Información conocida o disponible para el horizonte futuro.

    y
        Variable objetivo limpia.

La separación es explícita para evitar data leakage.

Ejemplo conceptual
------------------

Ventana histórica:

    [t-W, ..., t-1]

puede contener:

    potencia histórica
    energía histórica
    meteorología histórica
    calendario histórico

Horizonte futuro:

    [t, ..., t+H-1]

puede contener únicamente variables conocidas/disponibles para ese horizonte:

    calendario futuro
    meteorología futura disponible

Nunca debe contener:

    Potencia Activa futura real
    Potencia Activa_clean futura
    Energía Activa futura real
    Energía Reactiva futura real

IMPORTANTE
----------
Este módulo todavía NO construye ventanas 3D.

La construcción de:

    X_historical
    X_future
    y

en forma de tensores se realizará en:

    features/windows.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd


# =============================================================================
# EXCEPCIONES
# =============================================================================


class FeatureSelectionError(RuntimeError):
    """
    Error relacionado con la selección de variables.
    """

    pass


# =============================================================================
# RESULTADO
# =============================================================================


@dataclass
class FeatureSelection:
    """
    Resultado de la selección de variables.

    Attributes
    ----------
    historical_features
        Variables permitidas dentro de la ventana histórica.

    future_features
        Variables permitidas dentro del horizonte futuro.

    target
        Nombre de la variable objetivo limpia.

    raw_target
        Nombre de la variable objetivo original.
    """

    historical_features: list[str]

    future_features: list[str]

    target: str

    raw_target: str


# =============================================================================
# MAPEO CONFIG -> DATASET
# =============================================================================


ENERGY_FEATURE_MAP = {
    "active_power": "Potencia Activa",
    "active_energy": "Energía Activa",
    "reactive_energy": "Energía Reactiva",
}


WEATHER_FEATURE_MAP = {
    "temp": "TEMP",
    "temperature": "TEMP",
    "humidity": "HUM",
    "pressure": "PNM",
    "wind_direction": "DD",
    "wind_speed": "FF",
}


TEMPORAL_FEATURE_MAP = {
    "month": "month",
    "day_of_month": "day_of_month",
    "hour": "hour",
    "minute": "minute",
    "day_of_week": "day_of_week",
}


CYCLIC_FEATURE_MAP = {
    "hour_sin": "hour_sin",
    "hour_cos": "hour_cos",

    "day_of_week_sin": "day_of_week_sin",
    "day_of_week_cos": "day_of_week_cos",

    "day_of_year_sin": "day_of_year_sin",
    "day_of_year_cos": "day_of_year_cos",

    "month_sin": "month_sin",
    "month_cos": "month_cos",
}


# =============================================================================
# UTILIDADES
# =============================================================================


def _selected_from_config(
    config_section: Mapping[str, Any],
    feature_map: Mapping[str, str],
) -> list[str]:
    """
    Convierte una sección True/False del config en nombres de columnas.

    Ejemplo:

        {
            "temp": True,
            "humidity": True,
            "pressure": False
        }

    produce:

        ["TEMP", "HUM"]
    """

    selected: list[str] = []

    for config_name, column_name in feature_map.items():

        if config_section.get(
            config_name,
            False,
        ):

            if column_name not in selected:

                selected.append(
                    column_name
                )

    return selected


def _validate_columns_exist(
    df: pd.DataFrame,
    columns: list[str],
    *,
    group_name: str,
) -> None:
    """
    Comprueba que las variables seleccionadas existan realmente.
    """

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:

        raise FeatureSelectionError(
            f"Las siguientes variables seleccionadas para "
            f"{group_name} no existen en el dataset: {missing}"
        )


def _remove_duplicates(
    columns: list[str],
) -> list[str]:
    """
    Elimina duplicados preservando el orden.
    """

    return list(
        dict.fromkeys(
            columns
        )
    )


# =============================================================================
# ENERGÍA HISTÓRICA
# =============================================================================


def select_historical_energy_features(
    config: Mapping[str, Any],
) -> list[str]:
    """
    Selecciona variables eléctricas para X_historical.

    Las variables eléctricas medidas pueden utilizarse históricamente porque
    pertenecen al período anterior al instante de forecast.

    Ejemplos:

        Potencia Activa
        Energía Activa
        Energía Reactiva

    IMPORTANTE
    ----------
    La variable target limpia:

        Potencia Activa_clean

    NO se incorpora automáticamente como feature.

    De esta forma se mantiene separado:

        X_historical

    de:

        y
    """

    energy_config = config[
        "variables"
    ]["energy"]

    return _selected_from_config(
        energy_config,
        ENERGY_FEATURE_MAP,
    )


# =============================================================================
# METEOROLOGÍA
# =============================================================================


def select_weather_features(
    config: Mapping[str, Any],
) -> list[str]:
    """
    Selecciona las variables meteorológicas habilitadas.

    Estas variables podrán utilizarse históricamente.

    Para utilizarlas en X_future será necesario que el pipeline disponga de
    valores meteorológicos futuros válidos para el horizonte de forecast.
    """

    weather_config = config[
        "variables"
    ]["weather"]

    return _selected_from_config(
        weather_config,
        WEATHER_FEATURE_MAP,
    )


# =============================================================================
# VARIABLES TEMPORALES
# =============================================================================


def select_temporal_features(
    config: Mapping[str, Any],
) -> list[str]:
    """
    Selecciona variables temporales raw y cíclicas.

    Estas variables son seguras tanto históricamente como en el futuro porque
    pueden calcularse directamente a partir del timestamp.
    """

    temporal_config = config[
        "variables"
    ]["temporal"]

    cyclic_config = config[
        "variables"
    ]["cyclic"]

    raw = _selected_from_config(
        temporal_config,
        TEMPORAL_FEATURE_MAP,
    )

    cyclic = _selected_from_config(
        cyclic_config,
        CYCLIC_FEATURE_MAP,
    )

    return _remove_duplicates(
        raw + cyclic
    )


# =============================================================================
# SELECCIÓN COMPLETA
# =============================================================================


def build_feature_selection(
    df: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    future_weather_available: bool = False,
) -> FeatureSelection:
    """
    Construye la selección completa de variables.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset limpio con las variables temporales ya agregadas.

    config : Mapping
        Configuración completa.

    future_weather_available : bool
        Indica si existen valores meteorológicos futuros válidos para el
        horizonte de predicción.

        False:
            X_future contiene solamente variables temporales/calendario.

        True:
            X_future puede incluir también meteorología.

    Returns
    -------
    FeatureSelection
    """

    raw_target = config[
        "data"
    ]["energy"]["target_column"]

    clean_target = config[
        "data"
    ]["energy"]["clean_target_column"]

    if raw_target not in df.columns:

        raise FeatureSelectionError(
            f"No existe el target original {raw_target!r}."
        )

    if clean_target not in df.columns:

        raise FeatureSelectionError(
            f"No existe el target limpio {clean_target!r}. "
            "Debe ejecutarse primero el preprocessing."
        )

    # -------------------------------------------------------------------------
    # Variables eléctricas históricas
    # -------------------------------------------------------------------------

    historical_energy = (
        select_historical_energy_features(
            config
        )
    )

    # -------------------------------------------------------------------------
    # Meteorología
    # -------------------------------------------------------------------------

    weather = select_weather_features(
        config
    )

    # -------------------------------------------------------------------------
    # Tiempo / calendario
    # -------------------------------------------------------------------------

    temporal = select_temporal_features(
        config
    )

    # -------------------------------------------------------------------------
    # X HISTÓRICO
    # -------------------------------------------------------------------------
    #
    # Puede utilizar:
    #
    #   energía histórica
    #   meteorología histórica
    #   calendario histórico
    #

    historical_features = (
        historical_energy
        + weather
        + temporal
    )

    historical_features = (
        _remove_duplicates(
            historical_features
        )
    )

    # -------------------------------------------------------------------------
    # X FUTURO
    # -------------------------------------------------------------------------
    #
    # Las variables temporales siempre son conocidas.
    #
    # La meteorología solamente se incorpora cuando el caller confirma que
    # dispone de meteorología futura válida.
    #

    future_features = list(
        temporal
    )

    if future_weather_available:

        future_features = (
            weather
            + future_features
        )

    future_features = (
        _remove_duplicates(
            future_features
        )
    )

    # -------------------------------------------------------------------------
    # PROTECCIÓN ANTI-LEAKAGE
    # -------------------------------------------------------------------------

    forbidden_future_features = {
        raw_target,
        clean_target,
        "Energía Activa",
        "Energía Reactiva",
    }

    leaked = (
        forbidden_future_features
        & set(future_features)
    )

    if leaked:

        raise FeatureSelectionError(
            "Se detectaron variables reales futuras no permitidas "
            f"en X_future: {sorted(leaked)}"
        )

    # -------------------------------------------------------------------------
    # TARGET LIMPIO TAMPOCO DEBE APARECER EN X HISTÓRICO
    # -------------------------------------------------------------------------

    if clean_target in historical_features:

        raise FeatureSelectionError(
            f"{clean_target!r} no puede utilizarse simultáneamente "
            "como target limpio y feature histórica automática."
        )

    # -------------------------------------------------------------------------
    # Verificar existencia
    # -------------------------------------------------------------------------

    _validate_columns_exist(
        df,
        historical_features,
        group_name="X_historical",
    )

    _validate_columns_exist(
        df,
        future_features,
        group_name="X_future",
    )

    if not historical_features:

        raise FeatureSelectionError(
            "X_historical quedó vacío. Debe seleccionarse al menos "
            "una variable histórica."
        )

    if not future_features:

        raise FeatureSelectionError(
            "X_future quedó vacío. Debe seleccionarse al menos "
            "una variable futura."
        )

    return FeatureSelection(
        historical_features=historical_features,
        future_features=future_features,
        target=clean_target,
        raw_target=raw_target,
    )


# =============================================================================
# EXTRAER DATAFRAMES
# =============================================================================


def extract_selected_features(
    df: pd.DataFrame,
    selection: FeatureSelection,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
]:
    """
    Extrae físicamente X_historical, X_future e y.

    Returns
    -------
    tuple

        X_historical_df
        X_future_df
        y_series

    Importante
    ----------
    Todavía NO se crean ventanas.

    Todos los objetos mantienen el mismo índice temporal.
    """

    x_historical = df[
        selection.historical_features
    ].copy()

    x_future = df[
        selection.future_features
    ].copy()

    y = df[
        selection.target
    ].copy()

    return (
        x_historical,
        x_future,
        y,
    )


# =============================================================================
# RESUMEN
# =============================================================================


def print_feature_selection(
    selection: FeatureSelection,
) -> None:
    """
    Muestra un resumen legible de las variables seleccionadas.
    """

    print()
    print("=" * 70)
    print("SELECCIÓN DE VARIABLES")
    print("=" * 70)

    print()
    print(
        f"TARGET ORIGINAL: {selection.raw_target}"
    )

    print(
        f"TARGET MODELO:   {selection.target}"
    )

    print()
    print(
        f"X HISTÓRICO ({len(selection.historical_features)} variables)"
    )

    for feature in selection.historical_features:

        print(
            f"  - {feature}"
        )

    print()
    print(
        f"X FUTURO ({len(selection.future_features)} variables)"
    )

    for feature in selection.future_features:

        print(
            f"  - {feature}"
        )


# =============================================================================
# FUNCIÓN DE ALTO NIVEL
# =============================================================================


def select_features(
    df: pd.DataFrame,
    config: Mapping[str, Any],
    *,
    future_weather_available: bool = False,
) -> tuple[
    FeatureSelection,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
]:
    """
    Ejecuta selección + extracción de variables.

    Returns
    -------
    tuple

        selection
        X_historical
        X_future
        y
    """

    selection = build_feature_selection(
        df,
        config,
        future_weather_available=future_weather_available,
    )

    (
        x_historical,
        x_future,
        y,
    ) = extract_selected_features(
        df,
        selection,
    )

    print_feature_selection(
        selection
    )

    return (
        selection,
        x_historical,
        x_future,
        y,
    )