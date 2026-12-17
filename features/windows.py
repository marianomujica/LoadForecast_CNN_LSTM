"""
features/windows.py

Construcción de ventanas supervisadas para Load_Forecast_API.

Responsabilidad
---------------
Transforma las series temporales 2D:

    X_historical : (T, F_hist)
    X_future     : (T, F_future)
    y            : (T,)

en tensores:

    X_hist_windows   : (N, W, F_hist)
    X_future_windows : (N, H, F_future)
    y_windows        : (N, H)

donde:

    T = número total de timestamps
    N = número de ventanas generadas
    W = longitud de la ventana histórica
    H = horizonte de predicción
    F_hist = número de features históricas
    F_future = número de features futuras

Para cada instante de inicio de forecast t:

    X_hist    = [t-W, ..., t-1]
    X_future  = [t, ..., t+H-1]
    y         = [t, ..., t+H-1]

Por lo tanto, no existe superposición entre la ventana histórica y el
target futuro de una misma muestra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from config.defaults import get_steps_per_day


# =============================================================================
# EXCEPCIONES
# =============================================================================


class WindowCreationError(RuntimeError):
    """
    Error relacionado con la construcción de ventanas.
    """

    pass


# =============================================================================
# RESULTADO
# =============================================================================


@dataclass
class WindowedDataset:
    """
    Contenedor de las ventanas generadas.

    Attributes
    ----------
    x_historical
        Tensor:

            (N, W, F_hist)

    x_future
        Tensor:

            (N, H, F_future)

    y
        Tensor:

            (N, H)

    forecast_start
        Timestamp correspondiente al primer paso predicho de cada ventana.

    forecast_end
        Timestamp correspondiente al último paso predicho de cada ventana.

    historical_features
        Nombres de las variables históricas.

    future_features
        Nombres de las variables futuras.

    target_name
        Nombre del target.

    window_size
        W.

    horizon
        H.

    stride
        Separación entre comienzos consecutivos de forecast.
    """

    x_historical: np.ndarray

    x_future: np.ndarray

    y: np.ndarray

    forecast_start: pd.DatetimeIndex

    forecast_end: pd.DatetimeIndex

    historical_features: list[str]

    future_features: list[str]

    target_name: str

    window_size: int

    horizon: int

    stride: int

    def __len__(self) -> int:
        """
        Número de muestras/ventanas.
        """

        return self.x_historical.shape[0]


# =============================================================================
# PARÁMETROS TEMPORALES
# =============================================================================


def calculate_window_parameters(
    config: Mapping[str, Any],
) -> tuple[int, int, int]:
    """
    Calcula W, H y stride a partir de config.yaml.

    Se utilizan:

        resolution.value
        windows.history_days
        windows.horizon_days

    Returns
    -------
    tuple

        window_size
        horizon
        stride

    Regla actual
    ------------
    El stride se fija igual al horizonte:

        stride = horizon

    Esto reproduce la lógica day-ahead/multi-day no solapada utilizada
    actualmente por el pipeline.

    Ejemplo 15min
    -------------
    history_days = 4
    horizon_days = 1

        W = 4 * 96 = 384
        H = 1 * 96 = 96
        stride = 96

    Ejemplo 1h
    ----------
    history_days = 4
    horizon_days = 1

        W = 4 * 24 = 96
        H = 24
        stride = 24
    """

    resolution = config[
        "resolution"
    ]["value"]

    history_days = config[
        "windows"
    ]["history_days"]

    horizon_days = config[
        "windows"
    ]["horizon_days"]

    steps_per_day = get_steps_per_day(
        resolution
    )

    window_size = int(
        history_days
        * steps_per_day
    )

    horizon = int(
        horizon_days
        * steps_per_day
    )

    configured_stride = config[
        "windows"
    ].get(
        "stride",
        None,
    )

    if configured_stride is None:
        stride = horizon
    else:
        stride = int(
            configured_stride
        )

    if window_size <= 0:
        raise WindowCreationError(
            "window_size debe ser mayor que cero."
        )

    if horizon <= 0:
        raise WindowCreationError(
            "horizon debe ser mayor que cero."
        )

    return (
        window_size,
        horizon,
        stride,
    )


# =============================================================================
# VALIDACIONES
# =============================================================================


def _validate_inputs(
    x_historical: pd.DataFrame,
    x_future: pd.DataFrame,
    y: pd.Series,
) -> None:
    """
    Valida las tres series antes de construir ventanas.
    """

    if not isinstance(
        x_historical.index,
        pd.DatetimeIndex,
    ):
        raise WindowCreationError(
            "X_historical debe poseer DatetimeIndex."
        )

    if not isinstance(
        x_future.index,
        pd.DatetimeIndex,
    ):
        raise WindowCreationError(
            "X_future debe poseer DatetimeIndex."
        )

    if not isinstance(
        y.index,
        pd.DatetimeIndex,
    ):
        raise WindowCreationError(
            "y debe poseer DatetimeIndex."
        )

    if not x_historical.index.equals(
        x_future.index
    ):
        raise WindowCreationError(
            "X_historical y X_future no tienen índices idénticos."
        )

    if not x_historical.index.equals(
        y.index
    ):
        raise WindowCreationError(
            "X_historical e y no tienen índices idénticos."
        )

    if not x_historical.index.is_monotonic_increasing:
        raise WindowCreationError(
            "El índice temporal debe estar ordenado crecientemente."
        )

    if x_historical.index.has_duplicates:
        raise WindowCreationError(
            "El índice temporal contiene timestamps duplicados."
        )

    if x_historical.empty:
        raise WindowCreationError(
            "X_historical está vacío."
        )

    if x_future.empty:
        raise WindowCreationError(
            "X_future está vacío."
        )

    if y.empty:
        raise WindowCreationError(
            "y está vacío."
        )


# =============================================================================
# NaN / INFINITO
# =============================================================================


def _validate_numeric_values(
    x_historical: pd.DataFrame,
    x_future: pd.DataFrame,
    y: pd.Series,
) -> None:
    """
    Verifica que las variables utilizadas para crear ventanas no contengan
    NaN o infinito.

    La creación de ventanas es deliberadamente estricta.

    Si quedan valores faltantes después del preprocessing, deben resolverse
    antes de entrenar el modelo.
    """

    historical_values = x_historical.to_numpy(
        dtype=float
    )

    future_values = x_future.to_numpy(
        dtype=float
    )

    target_values = y.to_numpy(
        dtype=float
    )

    if np.isnan(
        historical_values
    ).any():

        raise WindowCreationError(
            "X_historical contiene NaN. "
            "Deben resolverse antes de crear ventanas."
        )

    if np.isnan(
        future_values
    ).any():

        raise WindowCreationError(
            "X_future contiene NaN. "
            "Deben resolverse antes de crear ventanas."
        )

    if np.isnan(
        target_values
    ).any():

        raise WindowCreationError(
            "y contiene NaN. "
            "Deben resolverse antes de crear ventanas."
        )

    if not np.isfinite(
        historical_values
    ).all():

        raise WindowCreationError(
            "X_historical contiene valores infinitos."
        )

    if not np.isfinite(
        future_values
    ).all():

        raise WindowCreationError(
            "X_future contiene valores infinitos."
        )

    if not np.isfinite(
        target_values
    ).all():

        raise WindowCreationError(
            "y contiene valores infinitos."
        )


# =============================================================================
# CONTINUIDAD TEMPORAL
# =============================================================================


def _expected_timedelta(
    config: Mapping[str, Any],
) -> pd.Timedelta:
    """
    Devuelve la separación temporal esperada entre dos muestras.
    """

    resolution = config[
        "resolution"
    ]["value"]

    if resolution == "15min":
        return pd.Timedelta(
            minutes=15
        )

    if resolution == "1h":
        return pd.Timedelta(
            hours=1
        )

    raise WindowCreationError(
        f"Resolución no soportada: {resolution!r}"
    )


def _window_is_continuous(
    index: pd.DatetimeIndex,
    *,
    start_position: int,
    end_position: int,
    expected_delta: pd.Timedelta,
) -> bool:
    """
    Comprueba que un segmento temporal sea continuo.

    El segmento considerado es:

        index[start_position:end_position]

    donde end_position es exclusivo.
    """

    segment = index[
        start_position:end_position
    ]

    if len(segment) <= 1:
        return True

    differences = segment[
        1:
    ] - segment[
        :-1
    ]

    return bool(
        (
            differences
            == expected_delta
        ).all()
    )


# =============================================================================
# CONSTRUCCIÓN DE VENTANAS
# =============================================================================


def create_windows(
    x_historical: pd.DataFrame,
    x_future: pd.DataFrame,
    y: pd.Series,
    config: Mapping[str, Any],
    *,
    stride: int | None = None,
    require_continuous_time: bool = True,
) -> WindowedDataset:
    """
    Construye las ventanas supervisadas.

    Parameters
    ----------
    x_historical
        Features históricas.

    x_future
        Features conocidas para el horizonte futuro.

    y
        Target limpio.

    config
        Configuración completa.

    stride
        Separación entre inicios consecutivos de forecast.

        Si es None:

            stride = horizon

    require_continuous_time
        Si True, una ventana se descarta cuando contiene un salto temporal.

    Returns
    -------
    WindowedDataset
    """

    _validate_inputs(
        x_historical,
        x_future,
        y,
    )

    _validate_numeric_values(
        x_historical,
        x_future,
        y,
    )

    (
        window_size,
        horizon,
        default_stride,
    ) = calculate_window_parameters(
        config
    )

    if stride is None:
        stride = default_stride

    if stride <= 0:
        raise WindowCreationError(
            "stride debe ser mayor que cero."
        )

    n_timestamps = len(
        x_historical
    )

    minimum_required = (
        window_size
        + horizon
    )

    if n_timestamps < minimum_required:
        raise WindowCreationError(
            "No existen suficientes observaciones para crear "
            "una ventana completa. "
            f"Disponibles={n_timestamps}, "
            f"requeridas={minimum_required}."
        )

    # -------------------------------------------------------------------------
    # Conversión a numpy
    # -------------------------------------------------------------------------

    historical_values = x_historical.to_numpy(
        dtype=np.float32
    )

    future_values = x_future.to_numpy(
        dtype=np.float32
    )

    target_values = y.to_numpy(
        dtype=np.float32
    )

    index = x_historical.index

    expected_delta = _expected_timedelta(
        config
    )

    # -------------------------------------------------------------------------
    # Contenedores
    # -------------------------------------------------------------------------

    historical_windows: list[
        np.ndarray
    ] = []

    future_windows: list[
        np.ndarray
    ] = []

    target_windows: list[
        np.ndarray
    ] = []

    forecast_start_list: list[
        pd.Timestamp
    ] = []

    forecast_end_list: list[
        pd.Timestamp
    ] = []

    skipped_discontinuous = 0

    # -------------------------------------------------------------------------
    # Cada forecast comienza en forecast_position.
    #
    # Historia:
    #
    #     forecast_position - W
    #         ...
    #     forecast_position - 1
    #
    # Futuro:
    #
    #     forecast_position
    #         ...
    #     forecast_position + H - 1
    # -------------------------------------------------------------------------

    last_forecast_start = (
        n_timestamps
        - horizon
    )

    for forecast_position in range(
        window_size,
        last_forecast_start + 1,
        stride,
    ):

        historical_start = (
            forecast_position
            - window_size
        )

        historical_end = (
            forecast_position
        )

        future_start = (
            forecast_position
        )

        future_end = (
            forecast_position
            + horizon
        )

        # ---------------------------------------------------------------------
        # Verificar continuidad de TODA la muestra.
        #
        # Se comprueba desde el primer dato histórico hasta el último dato
        # futuro.
        # ---------------------------------------------------------------------

        if require_continuous_time:

            continuous = _window_is_continuous(
                index,
                start_position=historical_start,
                end_position=future_end,
                expected_delta=expected_delta,
            )

            if not continuous:

                skipped_discontinuous += 1

                continue

        # ---------------------------------------------------------------------
        # X HISTÓRICO
        # ---------------------------------------------------------------------

        historical_window = historical_values[
            historical_start:
            historical_end
        ]

        # ---------------------------------------------------------------------
        # X FUTURO
        # ---------------------------------------------------------------------

        future_window = future_values[
            future_start:
            future_end
        ]

        # ---------------------------------------------------------------------
        # TARGET
        # ---------------------------------------------------------------------

        target_window = target_values[
            future_start:
            future_end
        ]

        # ---------------------------------------------------------------------
        # Verificación defensiva
        # ---------------------------------------------------------------------

        if historical_window.shape[0] != window_size:
            raise WindowCreationError(
                "Se generó una ventana histórica con longitud incorrecta."
            )

        if future_window.shape[0] != horizon:
            raise WindowCreationError(
                "Se generó una ventana futura con longitud incorrecta."
            )

        if target_window.shape[0] != horizon:
            raise WindowCreationError(
                "Se generó un target con longitud incorrecta."
            )

        # ---------------------------------------------------------------------
        # Guardar
        # ---------------------------------------------------------------------

        historical_windows.append(
            historical_window
        )

        future_windows.append(
            future_window
        )

        target_windows.append(
            target_window
        )

        forecast_start_list.append(
            index[
                future_start
            ]
        )

        forecast_end_list.append(
            index[
                future_end - 1
            ]
        )

    # -------------------------------------------------------------------------
    # Comprobar resultado
    # -------------------------------------------------------------------------

    if not historical_windows:
        raise WindowCreationError(
            "No fue posible generar ninguna ventana válida."
        )

    # -------------------------------------------------------------------------
    # Stack:
    #
    # lista de matrices
    #
    #       ↓
    #
    # tensor 3D
    # -------------------------------------------------------------------------

    x_hist_array = np.stack(
        historical_windows,
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    x_future_array = np.stack(
        future_windows,
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    y_array = np.stack(
        target_windows,
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    # -------------------------------------------------------------------------
    # Resumen
    # -------------------------------------------------------------------------

    print()
    print("=" * 70)
    print("CONSTRUCCIÓN DE VENTANAS")
    print("=" * 70)

    print(
        f"Window size (W): {window_size}"
    )

    print(
        f"Horizon (H):     {horizon}"
    )

    print(
        f"Stride:          {stride}"
    )

    print(
        f"Ventanas:        {x_hist_array.shape[0]}"
    )

    print()
    print(
        f"X historical: {x_hist_array.shape}"
    )

    print(
        f"X future:     {x_future_array.shape}"
    )

    print(
        f"y:            {y_array.shape}"
    )

    print()
    print(
        "Primer forecast: "
        f"{forecast_start_list[0]}"
    )

    print(
        "Último forecast: "
        f"{forecast_start_list[-1]}"
    )

    if require_continuous_time:

        print(
            "Ventanas descartadas por discontinuidad temporal: "
            f"{skipped_discontinuous}"
        )

    return WindowedDataset(
        x_historical=x_hist_array,
        x_future=x_future_array,
        y=y_array,
        forecast_start=pd.DatetimeIndex(
            forecast_start_list,
            name="forecast_start",
        ),
        forecast_end=pd.DatetimeIndex(
            forecast_end_list,
            name="forecast_end",
        ),
        historical_features=list(
            x_historical.columns
        ),
        future_features=list(
            x_future.columns
        ),
        target_name=(
            str(y.name)
            if y.name is not None
            else "target"
        ),
        window_size=window_size,
        horizon=horizon,
        stride=stride,
    )