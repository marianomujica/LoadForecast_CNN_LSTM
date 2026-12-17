"""
features

Paquete de ingeniería y selección de variables de Load_Forecast_API.

Responsabilidades
-----------------

Este paquete contiene:

1. Generación de variables temporales.
2. Selección de variables históricas y futuras.
3. Construcción de ventanas supervisadas.

Flujo conceptual
----------------

dataset_clean
    │
    ▼
temporal.py
    │
    ▼
dataset + variables temporales
    │
    ▼
feature_selector.py
    │
    ├── X_historical
    ├── X_future
    └── y
    │
    ▼
windows.py
    │
    ├── X_historical_windows
    ├── X_future_windows
    └── y_windows
"""


# =============================================================================
# VARIABLES TEMPORALES
# =============================================================================

from features.temporal import (
    TemporalFeatureError,
    add_temporal_features,
    calculate_decimal_hour,
    create_all_temporal_features,
    create_configured_temporal_features,
    create_day_of_week_cyclic_features,
    create_day_of_year_cyclic_features,
    create_hour_cyclic_features,
    create_month_cyclic_features,
    create_raw_temporal_features,
)


# =============================================================================
# SELECCIÓN DE VARIABLES
# =============================================================================

from features.feature_selector import (
    FeatureSelection,
    FeatureSelectionError,
    build_feature_selection,
    extract_selected_features,
    print_feature_selection,
    select_features,
    select_historical_energy_features,
    select_temporal_features,
    select_weather_features,
)


# =============================================================================
# CONSTRUCCIÓN DE VENTANAS
# =============================================================================

from features.windows import (
    WindowCreationError,
    WindowedDataset,
    calculate_window_parameters,
    create_windows,
)


# =============================================================================
# API PÚBLICA
# =============================================================================

__all__ = [
    # Temporal
    "TemporalFeatureError",
    "add_temporal_features",
    "calculate_decimal_hour",
    "create_all_temporal_features",
    "create_configured_temporal_features",
    "create_day_of_week_cyclic_features",
    "create_day_of_year_cyclic_features",
    "create_hour_cyclic_features",
    "create_month_cyclic_features",
    "create_raw_temporal_features",

    # Feature selector
    "FeatureSelection",
    "FeatureSelectionError",
    "build_feature_selection",
    "extract_selected_features",
    "print_feature_selection",
    "select_features",
    "select_historical_energy_features",
    "select_temporal_features",
    "select_weather_features",

    # Windows
    "WindowCreationError",
    "WindowedDataset",
    "calculate_window_parameters",
    "create_windows",
]