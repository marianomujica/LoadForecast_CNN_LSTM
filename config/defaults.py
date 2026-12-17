"""
config/defaults.py

Valores por defecto y constantes generales de LoadForecast_API.

Este módulo NO reemplaza al archivo config.yaml.

La lógica prevista es:

    config.yaml
        ↓
    config/loader.py
        ↓
    defaults.py (valores de respaldo)
        ↓
    config/validator.py
        ↓
    Pipeline

El usuario debería modificar normalmente config.yaml y no este archivo.

Los valores definidos aquí cumplen principalmente tres funciones:

1. Proporcionar valores de respaldo para parámetros opcionales.
2. Centralizar constantes utilizadas en distintos módulos.
3. Evitar valores "hardcodeados" distribuidos por el proyecto.

IMPORTANTE
----------
Los parámetros que puedan modificar de forma importante un experimento
científico deberían aparecer explícitamente en config.yaml.

Por ejemplo:
    - fechas
    - variables utilizadas
    - arquitectura del modelo
    - hiperparámetros
    - PCA
    - métricas
    - tratamiento de datos

Por ese motivo, defaults.py debe utilizarse como respaldo y no como un lugar
donde ocultar decisiones importantes del experimento.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict


# =============================================================================
# 1. INFORMACIÓN GENERAL DEL PROYECTO
# =============================================================================

PROJECT_NAME = "LoadForecast_API"

DEFAULT_SEED = 42


# =============================================================================
# 2. RESOLUCIONES TEMPORALES SOPORTADAS
# =============================================================================
#
# La información se centraliza aquí para evitar repetir, por ejemplo,
# "96 pasos por día" en distintos módulos.
#
# Si en el futuro se agrega una nueva resolución, este diccionario será uno
# de los lugares que habrá que ampliar.
#
# Ejemplo:
#
# "30min": {
#     "pandas_frequency": "30min",
#     "steps_per_day": 48,
# }
#

SUPPORTED_RESOLUTIONS: Dict[str, Dict[str, Any]] = {
    "15min": {
        "pandas_frequency": "15min",
        "steps_per_day": 96,
        "minutes_per_step": 15,
    },
    "1h": {
        "pandas_frequency": "1h",
        "steps_per_day": 24,
        "minutes_per_step": 60,
    },
}


# =============================================================================
# 3. MODOS DE EJUCIÓN
# =============================================================================
#
# Estos modos reemplazarán progresivamente la lógica anterior basada en
# variables como:
#
#     RE_TRAIN_BASE
#     RE_TRAIN_CORRECTOR
#
# La interpretación concreta de cada modo se implementará en pipeline/runner.py.
#

SUPPORTED_EXECUTION_MODES = (
    "train",
    "evaluate",
    "forecast",
    "full",
)


# =============================================================================
# 4. DISPOSITIVOS DE CÓMPUTO
# =============================================================================

SUPPORTED_DEVICES = (
    "cpu",
    "gpu",
    "auto",
)


# =============================================================================
# 5. MÉTODOS DE TRATAMIENTO DE CEROS
# =============================================================================
#
# "similar_days" será el nuevo método solicitado para las variables de energía.
#
# Su implementación NO se realiza aquí.
# Estará en:
#
#     preprocessing/zeros.py
#
# Este archivo solamente declara los métodos reconocidos por configuración.
#

SUPPORTED_ZERO_METHODS = (
    "similar_days",
    "linear_interpolation",
    "forward_fill",
    "backward_fill",
    "daily_mean",
    "none",
)


# =============================================================================
# 6. MÉTODOS PARA NaN
# =============================================================================

SUPPORTED_NAN_METHODS = (
    "similar_days",
    "linear_interpolation",
    "forward_fill",
    "backward_fill",
    "daily_mean",
    "none",
)


# =============================================================================
# 7. MÉTODOS DE DETECCIÓN/TRATAMIENTO DE OUTLIERS
# =============================================================================
#
# Inicialmente utilizaremos rolling_std porque corresponde al método definido
# en la configuración actual.
#
# La estructura permite incorporar luego:
#
#     IQR
#     MAD
#     Isolation Forest
#     Local Outlier Factor
#     etc.
#

SUPPORTED_OUTLIER_METHODS = (
    "rolling_std",
    "iqr",
    "none",
)


# =============================================================================
# 8. MÉTODOS DE ESCALADO
# =============================================================================

SUPPORTED_SCALING_METHODS = (
    "standard",
    "minmax",
    "robust",
    "none",
)


# =============================================================================
# 9. MODELOS BASE SOPORTADOS
# =============================================================================
#
# Inicialmente sólo implementaremos CNN-LSTM porque es el modelo que ya
# funciona actualmente.
#
# La selección real se realizará mediante:
#
#     models/base/factory.py
#
# De esta forma se podrán agregar modelos sin modificar el pipeline principal.
#

SUPPORTED_BASE_MODELS = (
    "cnn_lstm",
)


# =============================================================================
# 10. CORRECTORES DE RESIDUOS SOPORTADOS
# =============================================================================
#
# Inicialmente:
#
#     HistGradientBoostingRegressor
#
# Más adelante pueden agregarse:
#
#     xgboost
#     lightgbm
#     random_forest
#     neural_network
#     etc.
#

SUPPORTED_RESIDUAL_MODELS = (
    "hist_gradient_boosting",
)


# =============================================================================
# 11. FUNCIONES DE PÉRDIDA
# =============================================================================
#
# La implementación de estas funciones estará centralizada en:
#
#     models/losses.py
#
# Esto permitirá agregar nuevas losses sin modificar el entrenamiento.
#

SUPPORTED_BASE_LOSSES = (
    "huber",
    "mse",
    "mae",
)


SUPPORTED_RESIDUAL_LOSSES = (
    "squared_error",
    "absolute_error",
)


# =============================================================================
# 12. MÉTODOS PCA
# =============================================================================
#
# components podrá ser:
#
#     int
#         Número exacto de componentes.
#
#     float entre 0 y 1
#         Fracción mínima de varianza explicada.
#
# Ejemplos:
#
#     components: 10
#
#     components: 0.95
#
# La validación de estos casos se hará en config/validator.py.
#

DEFAULT_PCA_COMPONENTS = 0.95


# =============================================================================
# 13. MÉTODOS DE CORRELACIÓN
# =============================================================================

SUPPORTED_CORRELATION_METHODS = (
    "pearson",
    "spearman",
    "kendall",
)


# =============================================================================
# 14. MÉTRICAS DISPONIBLES
# =============================================================================
#
# Estas son las métricas que actualmente queremos conservar del modelo
# original.
#
# evaluation/metrics.py contendrá las implementaciones.
#

SUPPORTED_METRICS = (
    "mae",
    "rmse",
    "r2",
    "smape",
    "peak_mae",
    "peak_rmse",
    "peak_bias",
)


# =============================================================================
# 15. FORMATOS DE GRÁFICOS
# =============================================================================

SUPPORTED_PLOT_FORMATS = (
    "html",
    "svg",
)


# =============================================================================
# 16. CONFIGURACIÓN POR DEFECTO
# =============================================================================
#
# DEFAULT_CONFIG contiene valores de respaldo.
#
# IMPORTANTE:
#
# No es necesario que replique absolutamente todo config.yaml.
#
# Sin embargo, mantener una estructura equivalente facilita:
#
#     - cargar configuraciones incompletas;
#     - realizar tests;
#     - crear experimentos;
#     - incorporar una futura interfaz web;
#     - mantener compatibilidad con versiones anteriores.
#

DEFAULT_CONFIG: Dict[str, Any] = {

    # -------------------------------------------------------------------------
    # Proyecto
    # -------------------------------------------------------------------------

    "project": {
        "name": PROJECT_NAME,
        "seed": DEFAULT_SEED,
    },

    # -------------------------------------------------------------------------
    # Resolución temporal
    # -------------------------------------------------------------------------

    "resolution": {
        "value": "15min",
    },

    # -------------------------------------------------------------------------
    # Ventanas temporales
    # -------------------------------------------------------------------------

    "windows": {
        "history_days": 4,
        "horizon_days": 1,

        # None significa:
        #
        #     stride = horizon
        #
        # El valor, cuando se especifica, representa cantidad de pasos
        # temporales y puede ser menor, igual o mayor que el horizonte.
        "stride": None,
    },

    # -------------------------------------------------------------------------
    # División temporal
    # -------------------------------------------------------------------------

    "split": {
        "train_ratio": 0.60,
        "validation_ratio": 0.20,
        "test_ratio": 0.20,
        "tolerance": 1e-8,
    },

    # -------------------------------------------------------------------------
    # Preprocesamiento
    # -------------------------------------------------------------------------

    "preprocessing": {

        "zeros": {
            "energy_method": "similar_days",
            "weather_method": "linear_interpolation",

            # Pesos del método similar_days.
            #
            # alpha -> mismo instante del día anterior
            # beta  -> mismo instante del día siguiente
            #
            # El peso restante:
            #
            #     1 - alpha - beta
            #
            # corresponderá al promedio diario.
            #
            # La implementación deberá renormalizar los pesos cuando alguno
            # de los valores vecinos no esté disponible.
            "alpha": 0.50,
            "beta": 0.30,
        },

        "nan": {
            "energy_method": "similar_days",
            "weather_method": "linear_interpolation",
        },

        "outliers": {
            "enabled": True,
            "method": "rolling_std",
            "window": 96,
            "std_multiplier": 3.0,
        },

        "scaling": {
            "enabled": True,
            "method": "standard",
        },
    },

    # -------------------------------------------------------------------------
    # Modelo base
    # -------------------------------------------------------------------------

    "models": {

        "base": {
            "type": "cnn_lstm",

            "cnn_filters": 64,
            "cnn_kernel": 3,

            "lstm_encoder_units": 128,
            "lstm_encoder_dropout": 0.20,
            "lstm_encoder_recurrent_dropout": 0.00,

            "lstm_future_units": 128,
            "lstm_decoder_units": 128,

            "dense_decoder_units": 64,

            "loss": "huber",

            "learning_rate": 0.001,

            "epochs": 100,
            "batch_size": 32,

            "validation_patience": 15,
            "restore_best_weights": True,

            "save_training_history": True,
        },

        # ---------------------------------------------------------------------
        # Corrector residual
        # ---------------------------------------------------------------------

        "residual": {
            "enabled": True,
            "type": "hist_gradient_boosting",
            "learning_rate": 0.05,
            "max_iter": 350,
            "max_leaf_nodes": 31,
            "l2_regularization": 0.01,

            "loss": "absolute_error",

            "save_training_history": True,
        },
    },

    # -------------------------------------------------------------------------
    # PCA
    # -------------------------------------------------------------------------

    "pca": {

        "base": {
            "enabled": False,
            "components": DEFAULT_PCA_COMPONENTS,
            "fit_on_train_only": True,
            "historical_variables_only": True,
        },

        "residual": {
            "enabled": False,
            "components": DEFAULT_PCA_COMPONENTS,
            "fit_on_train_only": True,
            "historical_variables_only": True,
        },
    },

    # -------------------------------------------------------------------------
    # Evaluación
    # -------------------------------------------------------------------------

    "evaluation": {

        "metrics": {
            "enabled": {
                "mae": True,
                "rmse": True,
                "r2": True,
                "smape": True,
                "peak_mae": True,
                "peak_rmse": True,
                "peak_bias": True,
            },

            "peak_quantile": 0.90,
        },

        "regional": {
            "enabled": True,

            "by_season": True,
            "by_month": True,
            "by_hour": False,
            "by_day_of_week": False,
            "by_percentile": True,

            "percentile_regions": [
                0.00,
                0.50,
                0.90,
                1.00,
            ],
        },
    },

    # -------------------------------------------------------------------------
    # Gráficos
    # -------------------------------------------------------------------------

    "plots": {

        "html": True,
        "svg": False,

        "predictions": {
            "first_step": True,
            "full_day_ahead": True,
            "horizon_example": True,
            "selected_date_range": True,
        },

        "metrics": {
            "comparison": True,
            "regional_comparison": True,
        },

        "residuals": {
            "over_time": True,
            "distribution": True,
            "peak_scatter": True,
        },

        "training": {
            "base_model": True,
            "residual_model": True,
        },

        # Diagrama vectorial del pipeline/modelo realmente entrenado.
        #
        # Este gráfico se construirá en:
        #
        #     visualization/model_pipeline.py
        #
        # y podrá utilizarse directamente como base para figuras de papers.
        "model_pipeline": {
            "enabled": True,
            "format": "svg",
        },
    },

    # -------------------------------------------------------------------------
    # Correlación
    # -------------------------------------------------------------------------

    "correlation": {
        "enabled": False,
        "method": "pearson",

        "plots": {
            "correlation_matrix": True,
            "target_ranking": True,
            "scatterplots": True,
        },
    },

    # -------------------------------------------------------------------------
    # Experimentos
    # -------------------------------------------------------------------------

    "experiments": {

        # Barrido PCA independiente del PCA utilizado en una corrida normal.
        "pca": {
            "enabled": False,
            "max_components": 19,
            "include_no_pca": True,
            "sweep": True,
        },

        # Reservamos la estructura para optimización de hiperparámetros.
        # No se ejecutará mientras enabled sea False.
        "optimization": {
            "enabled": False,
            "method": "optuna",
            "n_trials": 50,
        },
    },

    # -------------------------------------------------------------------------
    # Ejecución
    # -------------------------------------------------------------------------

    "execution": {
        "mode": "full",
    },

    # -------------------------------------------------------------------------
    # Hardware
    # -------------------------------------------------------------------------

    "runtime": {
        "device": "cpu",
        "workers": 1,
    },

    # -------------------------------------------------------------------------
    # Resultados
    # -------------------------------------------------------------------------

    "results": {
        "output_path": "./results",

        "save_metrics_csv": True,
        "save_predictions": True,
        "save_models": True,
        "save_config_snapshot": True,
    },
}


# =============================================================================
# 17. FUNCIONES AUXILIARES
# =============================================================================


def get_default_config() -> Dict[str, Any]:
    """
    Devuelve una copia independiente de DEFAULT_CONFIG.

    Se utiliza deepcopy para impedir que otros módulos modifiquen
    accidentalmente la configuración global.

    Ejemplo
    -------
    config = get_default_config()

    config["project"]["seed"] = 123

    Esto NO modifica DEFAULT_CONFIG.
    """

    return deepcopy(DEFAULT_CONFIG)


def get_resolution_info(resolution: str) -> Dict[str, Any]:
    """
    Devuelve la información asociada a una resolución temporal.

    Parameters
    ----------
    resolution : str
        Resolución solicitada.

        Actualmente:
            "15min"
            "1h"

    Returns
    -------
    dict
        Información de la resolución.

    Raises
    ------
    ValueError
        Si la resolución no está soportada.
    """

    if resolution not in SUPPORTED_RESOLUTIONS:
        available = ", ".join(SUPPORTED_RESOLUTIONS.keys())

        raise ValueError(
            f"Resolución no soportada: '{resolution}'. "
            f"Resoluciones disponibles: {available}."
        )

    return deepcopy(SUPPORTED_RESOLUTIONS[resolution])


def get_steps_per_day(resolution: str) -> int:
    """
    Devuelve la cantidad de pasos temporales correspondientes a un día.

    Ejemplos
    --------
    15 minutos:
        96 pasos/día

    1 hora:
        24 pasos/día
    """

    resolution_info = get_resolution_info(resolution)

    return int(resolution_info["steps_per_day"])


def get_pandas_frequency(resolution: str) -> str:
    """
    Devuelve la frecuencia compatible con pandas correspondiente
    a una resolución.

    Ejemplos
    --------
    "15min" -> "15min"

    "1h" -> "1h"
    """

    resolution_info = get_resolution_info(resolution)

    return str(resolution_info["pandas_frequency"])