"""
config/validator.py

Validación de la configuración general de Load_Forecast_API.

Este módulo recibe la configuración previamente cargada por:

    config/loader.py

y verifica que sea coherente antes de comenzar cualquier procesamiento,
entrenamiento, evaluación o predicción.

Principio de diseño
-------------------
El validador NO corrige silenciosamente configuraciones incorrectas.

Por ejemplo, si:

    train_ratio + validation_ratio + test_ratio != 1

la ejecución se detiene y se informa el problema.

Esto es especialmente importante para mantener la reproducibilidad de los
experimentos científicos.

Flujo general
-------------

config.yaml
    ↓
loader.py
    ↓
validator.py
    ↓
pipeline
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from config.defaults import (
    SUPPORTED_BASE_LOSSES,
    SUPPORTED_BASE_MODELS,
    SUPPORTED_CORRELATION_METHODS,
    SUPPORTED_DEVICES,
    SUPPORTED_EXECUTION_MODES,
    SUPPORTED_METRICS,
    SUPPORTED_NAN_METHODS,
    SUPPORTED_OUTLIER_METHODS,
    SUPPORTED_RESIDUAL_LOSSES,
    SUPPORTED_RESIDUAL_MODELS,
    SUPPORTED_RESOLUTIONS,
    SUPPORTED_SCALING_METHODS,
    SUPPORTED_ZERO_METHODS,
)


# =============================================================================
# 1. EXCEPCIÓN ESPECÍFICA DE CONFIGURACIÓN
# =============================================================================


class ConfigValidationError(ValueError):
    """
    Error producido cuando la configuración del proyecto no es válida.

    Tener una excepción específica permite distinguir fácilmente entre:

        - errores de configuración;
        - errores de lectura de datos;
        - errores de entrenamiento;
        - errores de predicción;
        - errores internos del programa.
    """

    pass


# =============================================================================
# 2. FUNCIONES AUXILIARES
# =============================================================================


def _get_required(
    config: Mapping[str, Any],
    key_path: str,
) -> Any:
    """
    Obtiene un parámetro obligatorio utilizando una ruta separada por puntos.

    Ejemplo
    -------
    _get_required(config, "data.energy.path")

    equivale conceptualmente a:

    config["data"]["energy"]["path"]

    pero genera un mensaje de error más claro si la clave no existe.
    """

    current: Any = config

    for key in key_path.split("."):

        if not isinstance(current, Mapping) or key not in current:
            raise ConfigValidationError(
                f"Falta el parámetro obligatorio '{key_path}' "
                f"en la configuración."
            )

        current = current[key]

    if current is None:
        raise ConfigValidationError(
            f"El parámetro obligatorio '{key_path}' no puede ser null."
        )

    return current


def _require_non_empty_string(
    value: Any,
    key_path: str,
) -> str:
    """
    Comprueba que un parámetro sea un string no vacío.
    """

    if not isinstance(value, str) or not value.strip():
        raise ConfigValidationError(
            f"'{key_path}' debe ser un texto no vacío. "
            f"Valor recibido: {value!r}"
        )

    return value.strip()


def _require_bool(
    value: Any,
    key_path: str,
) -> None:
    """
    Comprueba que un parámetro sea booleano.
    """

    if not isinstance(value, bool):
        raise ConfigValidationError(
            f"'{key_path}' debe ser true o false. "
            f"Valor recibido: {value!r}"
        )


def _require_positive_int(
    value: Any,
    key_path: str,
) -> None:
    """
    Comprueba que un parámetro sea un entero positivo.
    """

    # bool es subclase de int en Python, por eso se excluye explícitamente.
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigValidationError(
            f"'{key_path}' debe ser un entero mayor que 0. "
            f"Valor recibido: {value!r}"
        )


def _require_non_negative_number(
    value: Any,
    key_path: str,
) -> None:
    """
    Comprueba que un parámetro sea numérico y >= 0.
    """

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value < 0
    ):
        raise ConfigValidationError(
            f"'{key_path}' debe ser un número mayor o igual que 0. "
            f"Valor recibido: {value!r}"
        )


def _require_positive_number(
    value: Any,
    key_path: str,
) -> None:
    """
    Comprueba que un parámetro sea numérico y > 0.
    """

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value <= 0
    ):
        raise ConfigValidationError(
            f"'{key_path}' debe ser un número mayor que 0. "
            f"Valor recibido: {value!r}"
        )


def _validate_choice(
    value: Any,
    allowed: tuple | list | set,
    key_path: str,
) -> None:
    """
    Verifica que un parámetro pertenezca a un conjunto de valores permitidos.
    """

    if value not in allowed:
        available = ", ".join(str(item) for item in allowed)

        raise ConfigValidationError(
            f"Valor no válido para '{key_path}': {value!r}.\n"
            f"Valores permitidos: {available}"
        )


def _parse_date(
    value: Any,
    key_path: str,
) -> datetime:
    """
    Convierte una fecha YYYY-MM-DD a datetime.

    Las fechas del proyecto se normalizan a este formato para evitar
    interpretaciones ambiguas entre Windows, Linux y distintas regiones.

    Ejemplo válido:
        2026-04-20
    """

    if not isinstance(value, str):
        raise ConfigValidationError(
            f"'{key_path}' debe tener formato YYYY-MM-DD. "
            f"Valor recibido: {value!r}"
        )

    try:
        return datetime.strptime(value, "%Y-%m-%d")

    except ValueError as exc:
        raise ConfigValidationError(
            f"Fecha inválida en '{key_path}': {value!r}.\n"
            f"Formato requerido: YYYY-MM-DD."
        ) from exc


# =============================================================================
# 3. VALIDACIÓN DE DATOS Y FECHAS
# =============================================================================


def _validate_data(config: Mapping[str, Any]) -> None:
    """
    Valida rutas, target y rangos temporales principales.
    """

    # -------------------------------------------------------------------------
    # Energía
    # -------------------------------------------------------------------------

    energy_path = _get_required(
        config,
        "data.energy.path",
    )

    _require_non_empty_string(
        energy_path,
        "data.energy.path",
    )

    target_column = _get_required(
        config,
        "data.energy.target_column",
    )

    _require_non_empty_string(
        target_column,
        "data.energy.target_column",
    )

    clean_target_column = _get_required(
        config,
        "data.energy.clean_target_column",
    )

    _require_non_empty_string(
        clean_target_column,
        "data.energy.clean_target_column",
    )

    if clean_target_column == target_column:
        raise ConfigValidationError(
            "'data.energy.clean_target_column' debe ser diferente de "
            "'data.energy.target_column'."
        )

    _require_non_empty_string(
        target_column,
        "data.energy.target_column",
    )

    # -------------------------------------------------------------------------
    # Meteorología
    # -------------------------------------------------------------------------

    weather_path = _get_required(
        config,
        "data.weather.path",
    )

    _require_non_empty_string(
        weather_path,
        "data.weather.path",
    )

    provider = _get_required(
        config,
        "data.weather.provider",
    )

    _require_non_empty_string(
        provider,
        "data.weather.provider",
    )

    station = _get_required(
        config,
        "data.weather.station",
    )

    _require_non_empty_string(
        station,
        "data.weather.station",
    )

    download_weather = _get_required(
        config,
        "data.weather.download",
    )

    _require_bool(
        download_weather,
        "data.weather.download",
    )

    skip_existing = _get_required(
        config,
        "data.weather.skip_existing",
    )

    _require_bool(
        skip_existing,
        "data.weather.skip_existing",
    )

    # -------------------------------------------------------------------------
    # Rango meteorológico
    # -------------------------------------------------------------------------

    weather_start = _parse_date(
        _get_required(config, "data.weather.start_date"),
        "data.weather.start_date",
    )

    weather_end = _parse_date(
        _get_required(config, "data.weather.end_date"),
        "data.weather.end_date",
    )

    if weather_start > weather_end:
        raise ConfigValidationError(
            "'data.weather.start_date' no puede ser posterior a "
            "'data.weather.end_date'."
        )

    # -------------------------------------------------------------------------
    # Rango del dataset utilizado
    # -------------------------------------------------------------------------

    dataset_start = _parse_date(
        _get_required(config, "data.dataset.start_date"),
        "data.dataset.start_date",
    )

    dataset_end = _parse_date(
        _get_required(config, "data.dataset.end_date"),
        "data.dataset.end_date",
    )

    if dataset_start > dataset_end:
        raise ConfigValidationError(
            "'data.dataset.start_date' no puede ser posterior a "
            "'data.dataset.end_date'."
        )

    # -------------------------------------------------------------------------
    # Fecha inicial de forecast
    # -------------------------------------------------------------------------

    forecast_start = _parse_date(
        _get_required(config, "data.forecast.start_date"),
        "data.forecast.start_date",
    )

    # No exigimos todavía que forecast_start esté dentro del dataset.
    #
    # Esto es intencional:
    # en modo forecast podremos querer predecir fechas posteriores al dataset
    # histórico utilizado para entrenamiento.
    #
    # La disponibilidad real de históricos y variables futuras se comprobará
    # posteriormente en data_builder.py / pipeline.


# =============================================================================
# 4. VALIDACIÓN DE RESOLUCIÓN Y VENTANAS
# =============================================================================


def _validate_resolution_and_windows(
    config: Mapping[str, Any],
) -> None:
    """
    Valida resolución, días históricos y horizonte.
    """

    resolution = _get_required(
        config,
        "resolution.value",
    )

    _validate_choice(
        resolution,
        tuple(SUPPORTED_RESOLUTIONS.keys()),
        "resolution.value",
    )

    history_days = _get_required(
        config,
        "windows.history_days",
    )

    horizon_days = _get_required(
        config,
        "windows.horizon_days",
    )

    _require_positive_int(
        history_days,
        "windows.history_days",
    )

    _require_positive_int(
        horizon_days,
        "windows.horizon_days",
    )

    # Restricciones solicitadas para la API.
    if not 1 <= history_days <= 7:
        raise ConfigValidationError(
            "'windows.history_days' debe estar entre 1 y 7 días."
        )

    if not 1 <= horizon_days <= 3:
        raise ConfigValidationError(
            "'windows.horizon_days' debe estar entre 1 y 3 días."
        )
    
    # -------------------------------------------------------------------------
    # Stride
    # -------------------------------------------------------------------------

    stride = config.get(
        "windows",
        {},
    ).get(
        "stride",
        None,
    )

    # None significa:
    #
    #     stride = horizon
    #
    # Si se especifica un valor, debe representar una cantidad positiva
    # de pasos temporales.
    #
    # No se impone ninguna relación con el horizonte:
    #
    #     stride < horizon  -> ventanas solapadas
    #     stride = horizon  -> ventanas consecutivas
    #     stride > horizon  -> separación entre forecasts

    if stride is not None:
        _require_positive_int(
            stride,
            "windows.stride",
        )

# =============================================================================
# 5. VALIDACIÓN DEL SPLIT TEMPORAL
# =============================================================================


def _validate_split(config: Mapping[str, Any]) -> None:
    """
    Comprueba el split temporal train / validation / test.
    """

    train = _get_required(
        config,
        "split.train_ratio",
    )

    validation = _get_required(
        config,
        "split.validation_ratio",
    )

    test = _get_required(
        config,
        "split.test_ratio",
    )

    tolerance = _get_required(
        config,
        "split.tolerance",
    )

    for name, value in (
        ("split.train_ratio", train),
        ("split.validation_ratio", validation),
        ("split.test_ratio", test),
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 < value < 1
        ):
            raise ConfigValidationError(
                f"'{name}' debe estar entre 0 y 1, sin incluir "
                f"los extremos. Valor recibido: {value!r}"
            )

    _require_non_negative_number(
        tolerance,
        "split.tolerance",
    )

    total = float(train) + float(validation) + float(test)

    if abs(total - 1.0) > float(tolerance):
        raise ConfigValidationError(
            "Las proporciones del split temporal deben sumar 1.\n"
            f"train      = {train}\n"
            f"validation = {validation}\n"
            f"test       = {test}\n"
            f"suma       = {total}"
        )


# =============================================================================
# 6. VALIDACIÓN DE VARIABLES
# =============================================================================


def _validate_variables(config: Mapping[str, Any]) -> None:
    """
    Comprueba que las variables seleccionables sean booleanas y que exista
    al menos una variable de entrada habilitada.

    No se valida aquí si las columnas existen físicamente en los CSV/TXT.
    Esa comprobación pertenece a los módulos de carga de datos.
    """

    variables = _get_required(
        config,
        "variables",
    )

    if not isinstance(variables, Mapping):
        raise ConfigValidationError(
            "'variables' debe ser un diccionario de configuración."
        )

    enabled_count = 0

    for group_name, group in variables.items():

        if not isinstance(group, Mapping):
            raise ConfigValidationError(
                f"'variables.{group_name}' debe ser un diccionario."
            )

        for variable_name, enabled in group.items():

            key_path = f"variables.{group_name}.{variable_name}"

            _require_bool(
                enabled,
                key_path,
            )

            if enabled:
                enabled_count += 1

    if enabled_count == 0:
        raise ConfigValidationError(
            "Debe existir al menos una variable habilitada en 'variables'."
        )


# =============================================================================
# 7. VALIDACIÓN DE PREPROCESAMIENTO
# =============================================================================


def _validate_preprocessing(config: Mapping[str, Any]) -> None:
    """
    Valida métodos de ceros, NaN, outliers y escalado.
    """

    # -------------------------------------------------------------------------
    # Ceros
    # -------------------------------------------------------------------------

    energy_zero_method = _get_required(
        config,
        "preprocessing.zeros.energy_method",
    )

    weather_zero_method = _get_required(
        config,
        "preprocessing.zeros.weather_method",
    )

    _validate_choice(
        energy_zero_method,
        SUPPORTED_ZERO_METHODS,
        "preprocessing.zeros.energy_method",
    )

    _validate_choice(
        weather_zero_method,
        (
            "linear_interpolation",
            "none",
        ),
        "preprocessing.zeros.weather_method",
    )

    alpha = _get_required(
        config,
        "preprocessing.zeros.alpha",
    )

    beta = _get_required(
        config,
        "preprocessing.zeros.beta",
    )

    for name, value in (
        ("preprocessing.zeros.alpha", alpha),
        ("preprocessing.zeros.beta", beta),
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ConfigValidationError(
                f"'{name}' debe estar entre 0 y 1. "
                f"Valor recibido: {value!r}"
            )

    if energy_zero_method == "similar_days":

        if alpha + beta > 1:
            raise ConfigValidationError(
                "Para el método 'similar_days' debe cumplirse:\n\n"
                "    alpha + beta <= 1\n\n"
                f"Valores actuales: alpha={alpha}, beta={beta}, "
                f"suma={alpha + beta}."
            )

    # -------------------------------------------------------------------------
    # NaN
    # -------------------------------------------------------------------------

    energy_nan_method = _get_required(
        config,
        "preprocessing.nan.energy_method",
    )

    weather_nan_method = _get_required(
        config,
        "preprocessing.nan.weather_method",
    )

    _validate_choice(
        energy_nan_method,
        SUPPORTED_NAN_METHODS,
        "preprocessing.nan.energy_method",
    )

    _validate_choice(
        weather_nan_method,
        SUPPORTED_NAN_METHODS,
        "preprocessing.nan.weather_method",
    )

    # -------------------------------------------------------------------------
    # Outliers
    # -------------------------------------------------------------------------

    outlier_enabled = _get_required(
        config,
        "preprocessing.outliers.enabled",
    )

    _require_bool(
        outlier_enabled,
        "preprocessing.outliers.enabled",
    )

    outlier_method = _get_required(
        config,
        "preprocessing.outliers.method",
    )

    _validate_choice(
        outlier_method,
        SUPPORTED_OUTLIER_METHODS,
        "preprocessing.outliers.method",
    )

    window = _get_required(
        config,
        "preprocessing.outliers.window",
    )

    _require_positive_int(
        window,
        "preprocessing.outliers.window",
    )

    std_multiplier = _get_required(
        config,
        "preprocessing.outliers.std_multiplier",
    )

    _require_positive_number(
        std_multiplier,
        "preprocessing.outliers.std_multiplier",
    )

    # -------------------------------------------------------------------------
    # Scaling
    # -------------------------------------------------------------------------

    scaling_enabled = _get_required(
        config,
        "preprocessing.scaling.enabled",
    )

    _require_bool(
        scaling_enabled,
        "preprocessing.scaling.enabled",
    )

    scaling_method = _get_required(
        config,
        "preprocessing.scaling.method",
    )

    _validate_choice(
        scaling_method,
        SUPPORTED_SCALING_METHODS,
        "preprocessing.scaling.method",
    )


# =============================================================================
# 8. VALIDACIÓN DEL MODELO BASE
# =============================================================================


def _validate_base_model(config: Mapping[str, Any]) -> None:
    """
    Valida selección e hiperparámetros generales del modelo base.

    Los parámetros particulares de nuevas arquitecturas podrán validarse
    posteriormente mediante validadores específicos por modelo.
    """

    model_type = _get_required(
        config,
        "models.base.type",
    )

    _validate_choice(
        model_type,
        SUPPORTED_BASE_MODELS,
        "models.base.type",
    )

    loss = _get_required(
        config,
        "models.base.loss",
    )

    _validate_choice(
        loss,
        SUPPORTED_BASE_LOSSES,
        "models.base.loss",
    )

    # -------------------------------------------------------------------------
    # CNN-LSTM
    # -------------------------------------------------------------------------

    if model_type == "cnn_lstm":

        positive_integer_parameters = (
            "cnn_filters",
            "cnn_kernel",
            "lstm_encoder_units",
            "lstm_future_units",
            "lstm_decoder_units",
            "dense_decoder_units",
            "epochs",
            "batch_size",
            "validation_patience",
        )

        for parameter in positive_integer_parameters:

            value = _get_required(
                config,
                f"models.base.{parameter}",
            )

            _require_positive_int(
                value,
                f"models.base.{parameter}",
            )

        # ---------------------------------------------------------------------
        # Dropout
        # ---------------------------------------------------------------------

        for parameter in (
            "lstm_encoder_dropout",
            "lstm_encoder_recurrent_dropout",
        ):

            value = _get_required(
                config,
                f"models.base.{parameter}",
            )

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value < 1
            ):
                raise ConfigValidationError(
                    f"'models.base.{parameter}' debe estar en el "
                    f"intervalo [0, 1). Valor recibido: {value!r}"
                )

        learning_rate = _get_required(
            config,
            "models.base.learning_rate",
        )

        _require_positive_number(
            learning_rate,
            "models.base.learning_rate",
        )

        restore_best_weights = _get_required(
            config,
            "models.base.restore_best_weights",
        )

        _require_bool(
            restore_best_weights,
            "models.base.restore_best_weights",
        )

        save_history = _get_required(
            config,
            "models.base.save_training_history",
        )

        _require_bool(
            save_history,
            "models.base.save_training_history",
        )


# =============================================================================
# 9. VALIDACIÓN DEL CORRECTOR RESIDUAL
# =============================================================================


def _validate_residual_model(config: Mapping[str, Any]) -> None:
    """
    Valida el corrector residual.
    """

    enabled = _get_required(
        config,
        "models.residual.enabled",
    )

    _require_bool(
        enabled,
        "models.residual.enabled",
    )

    model_type = _get_required(
        config,
        "models.residual.type",
    )

    _validate_choice(
        model_type,
        SUPPORTED_RESIDUAL_MODELS,
        "models.residual.type",
    )

    loss = _get_required(
        config,
        "models.residual.loss",
    )

    _validate_choice(
        loss,
        SUPPORTED_RESIDUAL_LOSSES,
        "models.residual.loss",
    )

    if model_type == "hist_gradient_boosting":

        learning_rate = _get_required(
            config,
            "models.residual.learning_rate",
        )

        _require_positive_number(
            learning_rate,
            "models.residual.learning_rate",
        )

        max_iter = _get_required(
            config,
            "models.residual.max_iter",
        )

        _require_positive_int(
            max_iter,
            "models.residual.max_iter",
        )

        max_leaf_nodes = _get_required(
            config,
            "models.residual.max_leaf_nodes",
        )

        _require_positive_int(
            max_leaf_nodes,
            "models.residual.max_leaf_nodes",
        )

        l2 = _get_required(
            config,
            "models.residual.l2_regularization",
        )

        _require_non_negative_number(
            l2,
            "models.residual.l2_regularization",
        )

        save_history = _get_required(
            config,
            "models.residual.save_training_history",
        )

        _require_bool(
            save_history,
            "models.residual.save_training_history",
        )


# =============================================================================
# 10. VALIDACIÓN PCA
# =============================================================================


def _validate_pca_block(
    config: Mapping[str, Any],
    block_name: str,
) -> None:
    """
    Valida una configuración PCA.

    Se utiliza tanto para:

        pca.base

    como para:

        pca.residual

    components puede ser:

        int > 0
            número exacto de componentes.

        float entre 0 y 1
            porcentaje/fracción de varianza explicada.

    Ejemplos:
        10
        0.95
    """

    prefix = f"pca.{block_name}"

    enabled = _get_required(
        config,
        f"{prefix}.enabled",
    )

    _require_bool(
        enabled,
        f"{prefix}.enabled",
    )

    components = _get_required(
        config,
        f"{prefix}.components",
    )

    # bool también es int, por eso se excluye.
    if isinstance(components, bool):
        raise ConfigValidationError(
            f"'{prefix}.components' no puede ser booleano."
        )

    if isinstance(components, int):

        if components <= 0:
            raise ConfigValidationError(
                f"'{prefix}.components' debe ser mayor que 0."
            )

    elif isinstance(components, float):

        if not 0 < components <= 1:
            raise ConfigValidationError(
                f"Si '{prefix}.components' es decimal, debe estar "
                f"en el intervalo (0, 1]. Valor recibido: {components}"
            )

    else:
        raise ConfigValidationError(
            f"'{prefix}.components' debe ser un entero positivo "
            f"o un decimal entre 0 y 1."
        )

    fit_train_only = _get_required(
        config,
        f"{prefix}.fit_on_train_only",
    )

    _require_bool(
        fit_train_only,
        f"{prefix}.fit_on_train_only",
    )

    historical_only = _get_required(
        config,
        f"{prefix}.historical_variables_only",
    )

    _require_bool(
        historical_only,
        f"{prefix}.historical_variables_only",
    )

    # -------------------------------------------------------------------------
    # Protección contra leakage
    # -------------------------------------------------------------------------
    #
    # En este proyecto el PCA debe ajustarse exclusivamente sobre TRAIN.
    #
    # No dejamos esta opción simplemente como una preferencia porque un PCA
    # ajustado con validation/test introduciría información futura en el
    # preprocesamiento.
    #

    if enabled and not fit_train_only:
        raise ConfigValidationError(
            f"'{prefix}.fit_on_train_only' debe ser true cuando PCA está "
            f"habilitado. El PCA debe ajustarse exclusivamente con TRAIN "
            f"para evitar data leakage."
        )


def _validate_pca(config: Mapping[str, Any]) -> None:
    """
    Valida PCA del modelo base y PCA del corrector residual por separado.
    """

    _validate_pca_block(
        config,
        "base",
    )

    _validate_pca_block(
        config,
        "residual",
    )


# =============================================================================
# 11. VALIDACIÓN DE EVALUACIÓN
# =============================================================================


def _validate_evaluation(config: Mapping[str, Any]) -> None:
    """
    Valida métricas globales, métricas de picos y análisis regional.
    """

    enabled_metrics = _get_required(
        config,
        "evaluation.metrics.enabled",
    )

    if not isinstance(enabled_metrics, Mapping):
        raise ConfigValidationError(
            "'evaluation.metrics.enabled' debe ser un diccionario."
        )

    if len(enabled_metrics) == 0:
        raise ConfigValidationError(
            "'evaluation.metrics.enabled' no puede estar vacío."
        )

    for metric_name, enabled in enabled_metrics.items():
        _validate_choice(
            metric_name,
            SUPPORTED_METRICS,
            f"evaluation.metrics.enabled.{metric_name}",
        )
        
        _require_bool(
            enabled,
            f"evaluation.metrics.enabled.{metric_name}",
        )

    if not any(enabled_metrics.values()):
        raise ConfigValidationError(
            "Debe existir al menos una métrica habilitada."
        )

    peak_quantile = _get_required(
        config,
        "evaluation.metrics.peak_quantile",
    )

    if (
        isinstance(peak_quantile, bool)
        or not isinstance(peak_quantile, (int, float))
        or not 0 < peak_quantile < 1
    ):
        raise ConfigValidationError(
            "'evaluation.metrics.peak_quantile' debe estar entre "
            "0 y 1, sin incluir los extremos."
        )

    # -------------------------------------------------------------------------
    # Métricas regionales
    # -------------------------------------------------------------------------

    regional_enabled = _get_required(
        config,
        "evaluation.regional.enabled",
    )

    _require_bool(
        regional_enabled,
        "evaluation.regional.enabled",
    )

    for parameter in (
        "by_season",
        "by_month",
        "by_hour",
        "by_day_of_week",
        "by_percentile",
    ):

        value = _get_required(
            config,
            f"evaluation.regional.{parameter}",
        )

        _require_bool(
            value,
            f"evaluation.regional.{parameter}",
        )

    percentile_regions = _get_required(
        config,
        "evaluation.regional.percentile_regions",
    )

    if not isinstance(percentile_regions, list):
        raise ConfigValidationError(
            "'evaluation.regional.percentile_regions' debe ser una lista."
        )

    if len(percentile_regions) < 2:
        raise ConfigValidationError(
            "'evaluation.regional.percentile_regions' debe contener "
            "al menos dos límites."
        )

    previous = None

    for value in percentile_regions:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ConfigValidationError(
                "Todos los valores de "
                "'evaluation.regional.percentile_regions' deben estar "
                "entre 0 y 1."
            )

        if previous is not None and value <= previous:
            raise ConfigValidationError(
                "'evaluation.regional.percentile_regions' debe estar "
                "ordenado de forma estrictamente creciente."
            )

        previous = value


# =============================================================================
# 12. VALIDACIÓN DE CORRELACIÓN
# =============================================================================


def _validate_correlation(config: Mapping[str, Any]) -> None:
    """
    Valida el módulo opcional de análisis de correlación.
    """

    enabled = _get_required(
        config,
        "correlation.enabled",
    )

    _require_bool(
        enabled,
        "correlation.enabled",
    )

    method = _get_required(
        config,
        "correlation.method",
    )

    _validate_choice(
        method,
        SUPPORTED_CORRELATION_METHODS,
        "correlation.method",
    )

    plots = _get_required(
        config,
        "correlation.plots",
    )

    if not isinstance(plots, Mapping):
        raise ConfigValidationError(
            "'correlation.plots' debe ser un diccionario."
        )

    for plot_name, value in plots.items():

        _require_bool(
            value,
            f"correlation.plots.{plot_name}",
        )


# =============================================================================
# 13. VALIDACIÓN DE GRÁFICOS
# =============================================================================


def _validate_plots(config: Mapping[str, Any]) -> None:
    """
    Valida las opciones generales de visualización.
    """

    html_enabled = _get_required(
        config,
        "plots.html",
    )

    svg_enabled = _get_required(
        config,
        "plots.svg",
    )

    _require_bool(
        html_enabled,
        "plots.html",
    )

    _require_bool(
        svg_enabled,
        "plots.svg",
    )

    # -------------------------------------------------------------------------
    # Grupos de gráficos
    # -------------------------------------------------------------------------

    for group_name in (
        "predictions",
        "metrics",
        "residuals",
        "training",
    ):

        group = _get_required(
            config,
            f"plots.{group_name}",
        )

        if not isinstance(group, Mapping):
            raise ConfigValidationError(
                f"'plots.{group_name}' debe ser un diccionario."
            )

        for plot_name, enabled in group.items():

            _require_bool(
                enabled,
                f"plots.{group_name}.{plot_name}",
            )

    # -------------------------------------------------------------------------
    # SVG del pipeline entrenado
    # -------------------------------------------------------------------------

    pipeline_enabled = _get_required(
        config,
        "plots.model_pipeline.enabled",
    )

    _require_bool(
        pipeline_enabled,
        "plots.model_pipeline.enabled",
    )

    pipeline_format = _get_required(
        config,
        "plots.model_pipeline.format",
    )

    _validate_choice(
        pipeline_format,
        ("svg",),
        "plots.model_pipeline.format",
    )


# =============================================================================
# 14. VALIDACIÓN DE EXPERIMENTOS
# =============================================================================


def _validate_experiments(config: Mapping[str, Any]) -> None:
    """
    Valida PCA sweep y optimización de hiperparámetros.
    """

    # -------------------------------------------------------------------------
    # PCA sweep
    # -------------------------------------------------------------------------

    pca_enabled = _get_required(
        config,
        "experiments.pca.enabled",
    )

    _require_bool(
        pca_enabled,
        "experiments.pca.enabled",
    )

    max_components = _get_required(
        config,
        "experiments.pca.max_components",
    )

    _require_positive_int(
        max_components,
        "experiments.pca.max_components",
    )

    include_no_pca = _get_required(
        config,
        "experiments.pca.include_no_pca",
    )

    _require_bool(
        include_no_pca,
        "experiments.pca.include_no_pca",
    )

    sweep = _get_required(
        config,
        "experiments.pca.sweep",
    )

    _require_bool(
        sweep,
        "experiments.pca.sweep",
    )

    # -------------------------------------------------------------------------
    # Optimización
    # -------------------------------------------------------------------------

    optimization_enabled = _get_required(
        config,
        "experiments.optimization.enabled",
    )

    _require_bool(
        optimization_enabled,
        "experiments.optimization.enabled",
    )

    optimization_method = _get_required(
        config,
        "experiments.optimization.method",
    )

    _validate_choice(
        optimization_method,
        ("optuna",),
        "experiments.optimization.method",
    )

    n_trials = _get_required(
        config,
        "experiments.optimization.n_trials",
    )

    _require_positive_int(
        n_trials,
        "experiments.optimization.n_trials",
    )


# =============================================================================
# 15. VALIDACIÓN DE EJECUCIÓN Y HARDWARE
# =============================================================================


def _validate_execution(config: Mapping[str, Any]) -> None:
    """
    Valida modo de ejecución y dispositivo.
    """

    mode = _get_required(
        config,
        "execution.mode",
    )

    _validate_choice(
        mode,
        SUPPORTED_EXECUTION_MODES,
        "execution.mode",
    )

    device = _get_required(
        config,
        "runtime.device",
    )

    _validate_choice(
        device,
        SUPPORTED_DEVICES,
        "runtime.device",
    )

    workers = _get_required(
        config,
        "runtime.workers",
    )

    _require_positive_int(
        workers,
        "runtime.workers",
    )


# =============================================================================
# 16. VALIDACIÓN DE RESULTADOS
# =============================================================================


def _validate_results(config: Mapping[str, Any]) -> None:
    """
    Valida configuración de almacenamiento de resultados.
    """

    output_path = _get_required(
        config,
        "results.output_path",
    )

    _require_non_empty_string(
        output_path,
        "results.output_path",
    )

    for parameter in (
        "save_metrics_csv",
        "save_predictions",
        "save_models",
        "save_config_snapshot",
    ):

        value = _get_required(
            config,
            f"results.{parameter}",
        )

        _require_bool(
            value,
            f"results.{parameter}",
        )


# =============================================================================
# 17. VALIDACIÓN PRINCIPAL
# =============================================================================


def validate_config(
    config: Mapping[str, Any],
) -> None:
    """
    Ejecuta todas las validaciones de configuración.

    Esta es la función que utilizará normalmente el pipeline.

    Parameters
    ----------
    config : Mapping
        Configuración devuelta por config.loader.load_config().

    Returns
    -------
    None
        Si la función termina sin excepción, la configuración pasó todas
        las validaciones implementadas.

    Raises
    ------
    ConfigValidationError
        Cuando se detecta una configuración inválida.

    Ejemplo
    -------

    from config.loader import load_config
    from config.validator import validate_config

    config = load_config("config.yaml")
    validate_config(config)

    print("Configuración válida")
    """

    if not isinstance(config, Mapping):
        raise ConfigValidationError(
            "La configuración debe ser un diccionario."
        )

    _validate_data(config)

    _validate_resolution_and_windows(config)

    _validate_split(config)

    _validate_variables(config)

    _validate_preprocessing(config)

    _validate_base_model(config)

    _validate_residual_model(config)

    _validate_pca(config)

    _validate_evaluation(config)

    _validate_correlation(config)

    _validate_plots(config)

    _validate_experiments(config)

    _validate_execution(config)

    _validate_results(config)


# =============================================================================
# 18. VALIDACIÓN + MENSAJE
# =============================================================================


def validate_config_verbose(
    config: Mapping[str, Any],
) -> bool:
    """
    Ejecuta validate_config() y muestra un mensaje si todo es correcto.

    Esta función resulta útil para:

        - run.py
        - pruebas manuales
        - interfaz web
        - debugging

    Returns
    -------
    bool
        True si la configuración es válida.

    Notes
    -----
    Los errores NO se ocultan.

    Si existe un error, ConfigValidationError continúa propagándose para
    impedir que el pipeline se ejecute.
    """

    validate_config(config)

    print("Configuración validada correctamente.")

    return True