"""
preprocessing

Paquete de preprocesamiento de Load_Forecast_API.

Este paquete contiene las operaciones necesarias para preparar los datos
antes del feature engineering, división temporal y entrenamiento.

Flujo conceptual
----------------

Datos crudos
    │
    ├── resolución / alineación
    │
    ├── tratamiento de ceros
    │
    ├── tratamiento de NaN
    │
    └── tratamiento de outliers
    │
    ▼
Dataset limpio
    │
    ▼
Feature engineering
    │
    ▼
Split temporal
    │
    ▼
Scaling (fit solamente con TRAIN)

El scaling pertenece al paquete preprocessing, pero debe ejecutarse después
del split temporal para evitar data leakage.
"""


# =============================================================================
# ALIGNMENT
# =============================================================================

from preprocessing.alignment import (
    AlignmentError,
    align_data_sources,
    align_energy_resolution,
    align_weather_resolution,
    align_weather_to_energy,
)


# =============================================================================
# ZEROS
# =============================================================================

from preprocessing.zeros import (
    ZeroTreatmentError,
    replace_zeros_daily_mean,
    replace_zeros_in_dataframe,
    replace_zeros_in_series,
    replace_zeros_similar_days,
)


# =============================================================================
# NaN
# =============================================================================

from preprocessing.nan import (
    NaNTreatmentError,
    replace_nan_daily_mean,
    replace_nan_in_dataframe,
    replace_nan_in_series,
    replace_nan_linear_interpolation,
    replace_nan_similar_days,
)


# =============================================================================
# OUTLIERS
# =============================================================================

from preprocessing.outliers import (
    OutlierTreatmentError,
    detect_outliers_iqr,
    detect_outliers_rolling_std,
    replace_outliers_in_dataframe,
    replace_outliers_in_series,
    replace_outliers_iqr,
    replace_outliers_rolling_std,
)


# =============================================================================
# CLEANING
# =============================================================================

from preprocessing.cleaning import (
    CleaningError,
    clean_energy_nan,
    clean_energy_zeros,
    clean_target_outliers,
    clean_weather_missing,
    combine_clean_data,
    preprocess_context,
    preprocess_data,
)


# =============================================================================
# SCALING
# =============================================================================

from preprocessing.scaling import (
    FittedScaler,
    ScalingError,
    create_scaler,
    fit_and_transform_splits,
    fit_dataframe_scaler,
    fit_target_scaler,
    inverse_transform_dataframe,
    inverse_transform_target,
    transform_dataframe,
    transform_target,
)


# =============================================================================
# PUBLIC API
# =============================================================================

__all__ = [
    # Alignment
    "AlignmentError",
    "align_data_sources",
    "align_energy_resolution",
    "align_weather_resolution",
    "align_weather_to_energy",

    # Zeros
    "ZeroTreatmentError",
    "replace_zeros_daily_mean",
    "replace_zeros_in_dataframe",
    "replace_zeros_in_series",
    "replace_zeros_similar_days",

    # NaN
    "NaNTreatmentError",
    "replace_nan_daily_mean",
    "replace_nan_in_dataframe",
    "replace_nan_in_series",
    "replace_nan_linear_interpolation",
    "replace_nan_similar_days",

    # Outliers
    "OutlierTreatmentError",
    "detect_outliers_iqr",
    "detect_outliers_rolling_std",
    "replace_outliers_in_dataframe",
    "replace_outliers_in_series",
    "replace_outliers_iqr",
    "replace_outliers_rolling_std",

    # Cleaning
    "CleaningError",
    "clean_energy_nan",
    "clean_energy_zeros",
    "clean_target_outliers",
    "clean_weather_missing",
    "combine_clean_data",
    "preprocess_context",
    "preprocess_data",

    # Scaling
    "FittedScaler",
    "ScalingError",
    "create_scaler",
    "fit_and_transform_splits",
    "fit_dataframe_scaler",
    "fit_target_scaler",
    "inverse_transform_dataframe",
    "inverse_transform_target",
    "transform_dataframe",
    "transform_target",
]