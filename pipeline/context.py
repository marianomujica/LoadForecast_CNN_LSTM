"""
pipeline/context.py

Contexto de ejecución de Load_Forecast_API.

Este módulo define el objeto PipelineContext, que centraliza el estado de una
ejecución completa del pipeline.

El objetivo es evitar pasar una gran cantidad de variables independientes
entre los distintos módulos.

Ejemplo conceptual
------------------

config.yaml
    ↓
PipelineContext
    │
    ├── configuración
    ├── datasets
    ├── splits
    ├── scalers
    ├── PCA
    ├── modelos
    ├── predicciones
    ├── métricas
    ├── historiales de entrenamiento
    └── rutas de resultados

Los módulos individuales modificarán únicamente la parte del contexto que les
corresponde.

Por ejemplo:

    data_builder.py
        → context.data

    scaling.py
        → context.scalers

    cnn_lstm.py
        → context.models

    evaluator.py
        → context.metrics

Esto facilita:
    - mantenimiento;
    - debugging;
    - ejecución desde API;
    - ejecución desde interfaz web;
    - experimentos reproducibles;
    - incorporación de nuevos modelos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4


# =============================================================================
# TIPOS
# =============================================================================

ConfigDict = Dict[str, Any]


# =============================================================================
# PIPELINE CONTEXT
# =============================================================================


@dataclass
class PipelineContext:
    """
    Contenedor del estado completo de una ejecución.

    Notes
    -----
    Se utiliza ``Any`` deliberadamente en varios campos.

    En esta etapa del proyecto todavía no queremos que pipeline/context.py
    dependa directamente de:

        pandas
        numpy
        tensorflow
        scikit-learn

    De esta forma el contexto permanece liviano y desacoplado.

    Más adelante, cada módulo será responsable del tipo concreto de objeto
    que almacena.
    """

    # =========================================================================
    # 1. CONFIGURACIÓN
    # =========================================================================

    config: ConfigDict

    # =========================================================================
    # 2. IDENTIFICACIÓN DE LA EJECUCIÓN
    # =========================================================================
    #
    # Cada ejecución recibe un identificador único.
    #
    # Esto será útil cuando la API o la interfaz web puedan lanzar más de
    # un experimento.
    #

    run_id: str = field(
        default_factory=lambda: uuid4().hex[:12]
    )

    created_at: datetime = field(
        default_factory=datetime.now
    )

    # =========================================================================
    # 3. ESTADO GENERAL
    # =========================================================================

    status: str = "created"

    current_stage: Optional[str] = None

    error_message: Optional[str] = None

    # =========================================================================
    # 4. DATOS
    # =========================================================================
    #
    # Aquí almacenaremos los DataFrames principales.
    #
    # Ejemplos futuros:
    #
    # context.data["energy_raw"]
    # context.data["weather_raw"]
    # context.data["dataset"]
    # context.data["features"]
    #

    data: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 5. SPLITS TEMPORALES
    # =========================================================================
    #
    # Ejemplos:
    #
    # context.splits["train"]
    # context.splits["validation"]
    # context.splits["test"]
    #

    splits: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 6. VENTANAS / TENSORES
    # =========================================================================
    #
    # Separar las ventanas de los DataFrames facilita distinguir:
    #
    #     datos tabulares
    #
    # de:
    #
    #     tensores utilizados por el modelo.
    #
    # Ejemplos:
    #
    # context.windows["X_train"]
    # context.windows["X_future_train"]
    # context.windows["y_train"]
    #

    windows: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 7. SCALERS
    # =========================================================================
    #
    # Aquí almacenaremos los objetos de escalado.
    #
    # Ejemplos:
    #
    # context.scalers["historical"]
    # context.scalers["future"]
    # context.scalers["target"]
    #
    # Los scalers deberán ajustarse exclusivamente utilizando TRAIN.
    #

    scalers: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 8. PCA
    # =========================================================================
    #
    # Tenemos dos PCA independientes:
    #
    #     base
    #     residual
    #
    # Ejemplo:
    #
    # context.pca["base"]
    # context.pca["residual"]
    #

    pca: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 9. MODELOS
    # =========================================================================
    #
    # Ejemplos:
    #
    # context.models["base"]
    # context.models["residual"]
    #

    models: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 10. HISTORIALES DE ENTRENAMIENTO
    # =========================================================================
    #
    # CNN-LSTM:
    #     loss por epoch
    #     validation loss por epoch
    #
    # HGBR:
    #     información de iteraciones disponible durante el entrenamiento
    #
    # Ejemplo:
    #
    # context.training_history["base"]
    # context.training_history["residual"]
    #

    training_history: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 11. PREDICCIONES
    # =========================================================================
    #
    # Podremos almacenar:
    #
    # context.predictions["base_train"]
    # context.predictions["base_validation"]
    # context.predictions["base_test"]
    #
    # context.predictions["corrected_train"]
    # context.predictions["corrected_validation"]
    # context.predictions["corrected_test"]
    #
    # context.predictions["forecast"]
    #

    predictions: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 12. RESIDUALES
    # =========================================================================
    #
    # Separados de las predicciones porque serán utilizados tanto para:
    #
    #     entrenamiento del corrector
    #     análisis de errores
    #     gráficos
    #

    residuals: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 13. MÉTRICAS
    # =========================================================================
    #
    # Ejemplo:
    #
    # context.metrics["base"]["test"]
    # context.metrics["corrected"]["test"]
    #
    # o métricas regionales:
    #
    # context.metrics["regional"]
    #

    metrics: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 14. RESULTADOS DE ANÁLISIS
    # =========================================================================
    #
    # Resultados auxiliares que no pertenecen directamente a las métricas.
    #
    # Por ejemplo:
    #
    # context.analysis["correlation"]
    # context.analysis["pca"]
    # context.analysis["peak_threshold"]
    #

    analysis: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 15. METADATA
    # =========================================================================
    #
    # Información descriptiva de la ejecución.
    #
    # Ejemplos:
    #
    # feature_names
    # horizon
    # window_size
    # steps_per_day
    # dimensiones de tensores
    # fechas efectivamente utilizadas
    #

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    # =========================================================================
    # 16. RUTAS
    # =========================================================================
    #
    # Directorios de salida específicos de esta ejecución.
    #
    # Se inicializarán mediante initialize_output_paths().
    #

    paths: Dict[str, Path] = field(
        default_factory=dict
    )

    # =========================================================================
    # 17. LOG DE ETAPAS
    # =========================================================================
    #
    # Registro simple de los pasos realizados.
    #
    # No reemplaza al módulo logging de Python.
    #
    # Más adelante podremos tener ambos:
    #
    #     context.stage_log
    #         → resumen estructurado
    #
    #     logging
    #         → log detallado en archivo/consola
    #

    stage_log: List[Dict[str, Any]] = field(
        default_factory=list
    )

    # =========================================================================
    # MÉTODOS
    # =========================================================================

    def set_stage(
        self,
        stage: str,
        status: str = "running",
    ) -> None:
        """
        Actualiza la etapa actual del pipeline.

        Parameters
        ----------
        stage : str
            Nombre de la etapa.

        status : str
            Estado general de la ejecución.
        """

        self.current_stage = stage
        self.status = status

        self.stage_log.append(
            {
                "timestamp": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "stage": stage,
                "status": status,
            }
        )

    # -------------------------------------------------------------------------

    def mark_completed(self) -> None:
        """
        Marca la ejecución completa como finalizada correctamente.
        """

        self.status = "completed"
        self.current_stage = None

        self.stage_log.append(
            {
                "timestamp": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "stage": "pipeline",
                "status": "completed",
            }
        )

    # -------------------------------------------------------------------------

    def mark_failed(
        self,
        error: Exception | str,
    ) -> None:
        """
        Marca la ejecución como fallida.

        Parameters
        ----------
        error : Exception | str
            Error que provocó la interrupción.
        """

        self.status = "failed"
        self.error_message = str(error)

        self.stage_log.append(
            {
                "timestamp": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "stage": self.current_stage,
                "status": "failed",
                "error": self.error_message,
            }
        )

    # -------------------------------------------------------------------------

    def add_metadata(
        self,
        key: str,
        value: Any,
    ) -> None:
        """
        Agrega información a metadata.
        """

        self.metadata[key] = value

    # -------------------------------------------------------------------------

    def get_metadata(
        self,
        key: str,
        default: Any = None,
    ) -> Any:
        """
        Obtiene información almacenada en metadata.
        """

        return self.metadata.get(
            key,
            default,
        )

    # -------------------------------------------------------------------------

    def initialize_output_paths(self) -> None:
        """
        Construye las rutas de salida de la ejecución.

        La estructura será:

        results/
        ├── metrics/
        ├── predictions/
        ├── html/
        ├── svg/
        ├── training/
        ├── pca/
        ├── correlation/
        └── models/

        Notes
        -----
        Esta función solamente construye las rutas en memoria.

        NO crea todavía los directorios físicamente.

        La creación efectiva se realizará en el módulo encargado de
        almacenamiento/exportación.
        """

        output_root = Path(
            self.config["results"]["output_path"]
        )

        self.paths = {
            "root": output_root,
            "metrics": output_root / "metrics",
            "predictions": output_root / "predictions",
            "html": output_root / "html",
            "svg": output_root / "svg",
            "training": output_root / "training",
            "pca": output_root / "pca",
            "correlation": output_root / "correlation",
            "models": output_root / "models",
        }

    # -------------------------------------------------------------------------

    def get_path(
        self,
        name: str,
    ) -> Path:
        """
        Devuelve una ruta de salida registrada.

        Parameters
        ----------
        name : str
            Nombre de la ruta.

        Ejemplos:
            "models"
            "metrics"
            "svg"

        Raises
        ------
        KeyError
            Si la ruta todavía no fue inicializada o no existe.
        """

        if name not in self.paths:
            raise KeyError(
                f"La ruta '{name}' no está registrada en PipelineContext."
            )

        return self.paths[name]

    # -------------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        """
        Devuelve un resumen liviano de la ejecución.

        Importante
        ----------
        No incluye DataFrames, tensores ni modelos completos.

        Esto permitirá devolver información desde la API sin intentar
        serializar objetos grandes o incompatibles con JSON.
        """

        return {
            "run_id": self.run_id,
            "created_at": self.created_at.isoformat(
                timespec="seconds"
            ),
            "status": self.status,
            "current_stage": self.current_stage,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }


# =============================================================================
# FUNCIÓN DE CONSTRUCCIÓN
# =============================================================================


def create_pipeline_context(
    config: ConfigDict,
) -> PipelineContext:
    """
    Crea un PipelineContext a partir de una configuración ya validada.

    Parameters
    ----------
    config : dict
        Configuración cargada y validada.

    Returns
    -------
    PipelineContext
        Nuevo contexto de ejecución.

    Notes
    -----
    Esta función no vuelve a validar config.

    El flujo correcto será:

        config = load_and_validate_config()

        context = create_pipeline_context(config)
    """

    context = PipelineContext(
        config=config,
    )

    context.initialize_output_paths()

    return context