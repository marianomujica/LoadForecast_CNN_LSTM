"""
pipeline/runner.py

Orquestador principal de Load_Forecast_API.

Este módulo define el flujo general de ejecución del sistema.

Responsabilidad
---------------
runner.py decide:

    - qué etapas deben ejecutarse;
    - en qué orden;
    - qué modo de ejecución se está utilizando;
    - cómo actualizar el estado de PipelineContext;
    - cómo manejar errores producidos durante el pipeline.

No debe contener la implementación matemática específica de:

    - limpieza de datos;
    - interpolación;
    - generación de features;
    - PCA;
    - CNN-LSTM;
    - HGBR;
    - métricas;
    - gráficos.

Cada una de esas responsabilidades pertenece a su módulo correspondiente.

Flujo general esperado
----------------------

config
  ↓
PipelineRunner
  ↓
datos
  ↓
preprocesamiento
  ↓
features
  ↓
split temporal
  ↓
scaling
  ↓
PCA base
  ↓
ventanas
  ↓
modelo base
  ↓
predicciones base
  ↓
residuales
  ↓
PCA residual
  ↓
corrector residual
  ↓
predicción corregida
  ↓
evaluación
  ↓
visualización
  ↓
guardado

IMPORTANTE
----------
En esta primera versión algunas etapas todavía son placeholders.

A medida que construyamos los módulos correspondientes, estos placeholders
serán reemplazados por llamadas reales sin modificar la arquitectura general.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from config import load_and_validate_config
from pipeline.context import PipelineContext, create_pipeline_context


# =============================================================================
# TIPOS
# =============================================================================

StageFunction = Callable[[PipelineContext], None]


# =============================================================================
# EXCEPCIONES
# =============================================================================


class PipelineError(RuntimeError):
    """
    Error general producido durante la ejecución del pipeline.
    """

    pass


# =============================================================================
# PIPELINE RUNNER
# =============================================================================


class PipelineRunner:
    """
    Orquestador principal del pipeline de predicción de demanda.

    Parameters
    ----------
    context : PipelineContext
        Contexto de ejecución previamente creado.

    Notes
    -----
    PipelineRunner no debe almacenar una copia independiente de los datos.

    Todo el estado mutable de una corrida se mantiene dentro de:

        self.context
    """

    def __init__(
        self,
        context: PipelineContext,
    ) -> None:

        self.context = context

        # Registro interno de etapas.
        #
        # En este momento las etapas apuntan a métodos placeholder.
        # Posteriormente estos métodos llamarán a los módulos reales.

        self._stages: Dict[str, StageFunction] = {
            "data": self._stage_data,
            "preprocessing": self._stage_preprocessing,
            "features": self._stage_features,
            "split": self._stage_split,
            "scaling": self._stage_scaling,
            "pca_base": self._stage_pca_base,
            "windows": self._stage_windows,
            "base_model": self._stage_base_model,
            "base_prediction": self._stage_base_prediction,
            "residual_features": self._stage_residual_features,
            "pca_residual": self._stage_pca_residual,
            "residual_model": self._stage_residual_model,
            "corrected_prediction": self._stage_corrected_prediction,
            "evaluation": self._stage_evaluation,
            "visualization": self._stage_visualization,
            "save_results": self._stage_save_results,
        }

    # =========================================================================
    # EJECUCIÓN PRINCIPAL
    # =========================================================================

    def run(self) -> PipelineContext:
        """
        Ejecuta el pipeline según execution.mode.

        Modos soportados
        ----------------
        train
            Prepara los datos y entrena los modelos.

        evaluate
            Evalúa modelos previamente disponibles.

        forecast
            Genera una predicción a partir de modelos previamente entrenados.

        full
            Ejecuta el flujo completo:
            preparación + entrenamiento + evaluación + visualización.

        Returns
        -------
        PipelineContext
            Contexto actualizado después de la ejecución.
        """

        mode = self.context.config["execution"]["mode"]

        try:

            self.context.status = "running"

            if mode == "train":
                self._run_train()

            elif mode == "evaluate":
                self._run_evaluate()

            elif mode == "forecast":
                self._run_forecast()

            elif mode == "full":
                self._run_full()

            else:
                # Normalmente nunca deberíamos llegar aquí porque
                # validator.py ya comprueba execution.mode.
                raise PipelineError(
                    f"Modo de ejecución no reconocido: {mode!r}"
                )

            self.context.mark_completed()

            return self.context

        except Exception as exc:

            self.context.mark_failed(exc)

            # No ocultamos el error.
            #
            # Es importante que durante desarrollo y experimentación científica
            # podamos ver el traceback original.
            raise

    # =========================================================================
    # MODOS DE EJECUCIÓN
    # =========================================================================

    def _run_train(self) -> None:
        """
        Pipeline destinado al entrenamiento.

        Incluye la preparación completa de los datos y el entrenamiento de:

            - modelo base;
            - corrector residual.

        No ejecuta obligatoriamente toda la generación de gráficos finales.
        """

        stages = [
            "data",
            "preprocessing",
            "features",
            "split",
            "scaling",
            "pca_base",
            "windows",
            "base_model",
            "base_prediction",
            "residual_features",
            "pca_residual",
            "residual_model",
            "save_results",
        ]

        self._execute_stages(stages)

    # -------------------------------------------------------------------------

    def _run_evaluate(self) -> None:
        """
        Pipeline destinado a evaluar modelos existentes.

        En una implementación posterior:

            base_model
            residual_model

        serán cargados desde disco en lugar de volver a entrenarse.
        """

        stages = [
            "data",
            "preprocessing",
            "features",
            "split",
            "scaling",
            "pca_base",
            "windows",
            "base_model",
            "base_prediction",
            "residual_features",
            "pca_residual",
            "residual_model",
            "corrected_prediction",
            "evaluation",
            "visualization",
            "save_results",
        ]

        self._execute_stages(stages)

    # -------------------------------------------------------------------------

    def _run_forecast(self) -> None:
        """
        Pipeline destinado a generar una predicción futura.

        Este modo utilizará:

            data.forecast.start_date

        y deberá cargar modelos previamente entrenados.

        En particular, las variables futuras deberán provenir únicamente de
        información disponible al momento de emitir el forecast.

        Ejemplo:

            variables temporales futuras
            +
            pronóstico meteorológico

        y nunca demanda real futura.
        """

        stages = [
            "data",
            "preprocessing",
            "features",
            "scaling",
            "pca_base",
            "windows",
            "base_model",
            "base_prediction",
            "residual_features",
            "pca_residual",
            "residual_model",
            "corrected_prediction",
            "visualization",
            "save_results",
        ]

        self._execute_stages(stages)

    # -------------------------------------------------------------------------

    def _run_full(self) -> None:
        """
        Ejecuta el pipeline completo.

        Este será inicialmente el modo equivalente al funcionamiento completo
        del script científico original.
        """

        stages = [
            "data",
            "preprocessing",
            "features",
            "split",
            "scaling",
            "pca_base",
            "windows",
            "base_model",
            "base_prediction",
            "residual_features",
            "pca_residual",
            "residual_model",
            "corrected_prediction",
            "evaluation",
            "visualization",
            "save_results",
        ]

        self._execute_stages(stages)

    # =========================================================================
    # EJECUTOR DE ETAPAS
    # =========================================================================

    def _execute_stages(
        self,
        stages: list[str],
    ) -> None:
        """
        Ejecuta secuencialmente una lista de etapas.

        Parameters
        ----------
        stages : list[str]
            Nombres de las etapas registradas.
        """

        for stage_name in stages:

            if stage_name not in self._stages:
                raise PipelineError(
                    f"La etapa '{stage_name}' no está registrada."
                )

            self._execute_stage(stage_name)

    # -------------------------------------------------------------------------

    def _execute_stage(
        self,
        stage_name: str,
    ) -> None:
        """
        Ejecuta una etapa individual y actualiza PipelineContext.
        """

        stage_function = self._stages[stage_name]

        self.context.set_stage(
            stage=stage_name,
            status="running",
        )

        print(
            f"[{self.context.run_id}] "
            f"Ejecutando etapa: {stage_name}"
        )

        stage_function(self.context)

        # Registramos que la etapa terminó correctamente.
        self.context.stage_log.append(
            {
                "stage": stage_name,
                "status": "completed",
            }
        )

    # =========================================================================
    # ETAPAS DEL PIPELINE
    # =========================================================================
    #
    # IMPORTANTE
    #
    # Estas funciones son intencionalmente pequeñas.
    #
    # A medida que creemos los módulos reales, cada una hará algo como:
    #
    #     from data.data_builder import build_dataset
    #
    #     context.data["dataset"] = build_dataset(context.config)
    #
    # De esta forma runner.py seguirá siendo un ORQUESTADOR y no se convertirá
    # nuevamente en un script monolítico.
    # =========================================================================

    def _stage_data(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Carga y construye los datos iniciales.

        Implementación futura:
            data/data_builder.py
        """

        self._placeholder(
            "data",
            "Carga de energía, meteorología y construcción del dataset.",
        )

    # -------------------------------------------------------------------------

    def _stage_preprocessing(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Limpieza de ceros, NaN, outliers y alineación temporal.

        Implementación futura:
            preprocessing/
        """

        self._placeholder(
            "preprocessing",
            "Limpieza y preprocesamiento de datos.",
        )

    # -------------------------------------------------------------------------

    def _stage_features(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Construcción y selección de variables.

        Implementación futura:
            features/
        """

        self._placeholder(
            "features",
            "Feature engineering y selección de variables.",
        )

    # -------------------------------------------------------------------------

    def _stage_split(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Split temporal train / validation / test.

        Debe mantener orden cronológico y no utilizar shuffle.
        """

        self._placeholder(
            "split",
            "Split temporal train/validation/test.",
        )

    # -------------------------------------------------------------------------

    def _stage_scaling(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Escalado de variables.

        Los scalers deberán ajustarse únicamente con TRAIN.
        """

        self._placeholder(
            "scaling",
            "Escalado fit sobre TRAIN.",
        )

    # -------------------------------------------------------------------------

    def _stage_pca_base(
        self,
        context: PipelineContext,
    ) -> None:
        """
        PCA opcional para las variables históricas del modelo base.

        El PCA deberá ajustarse únicamente con TRAIN.
        """

        if not context.config["pca"]["base"]["enabled"]:

            print("  PCA base deshabilitado.")

            return

        self._placeholder(
            "pca_base",
            "PCA del modelo base.",
        )

    # -------------------------------------------------------------------------

    def _stage_windows(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Construcción de ventanas temporales para el modelo seq2seq.
        """

        self._placeholder(
            "windows",
            "Construcción de ventanas y tensores.",
        )

    # -------------------------------------------------------------------------

    def _stage_base_model(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Entrena o carga el modelo base según el modo de ejecución.
        """

        mode = context.config["execution"]["mode"]

        if mode in ("train", "full"):

            action = "Entrenamiento del modelo base."

        else:

            action = "Carga del modelo base previamente entrenado."

        self._placeholder(
            "base_model",
            action,
        )

    # -------------------------------------------------------------------------

    def _stage_base_prediction(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Genera las predicciones del modelo base.
        """

        self._placeholder(
            "base_prediction",
            "Predicción del modelo base.",
        )

    # -------------------------------------------------------------------------

    def _stage_residual_features(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Construye las variables utilizadas por el corrector residual.

        Esta etapa será especialmente importante para evitar leakage.

        Las features del corrector deberán utilizar únicamente información
        disponible en el instante de predicción.
        """

        self._placeholder(
            "residual_features",
            "Construcción de features del corrector residual.",
        )

    # -------------------------------------------------------------------------

    def _stage_pca_residual(
        self,
        context: PipelineContext,
    ) -> None:
        """
        PCA opcional e independiente para el corrector residual.
        """

        if not context.config["pca"]["residual"]["enabled"]:

            print("  PCA residual deshabilitado.")

            return

        self._placeholder(
            "pca_residual",
            "PCA del corrector residual.",
        )

    # -------------------------------------------------------------------------

    def _stage_residual_model(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Entrena o carga el corrector residual.
        """

        mode = context.config["execution"]["mode"]

        if mode in ("train", "full"):

            action = "Entrenamiento del corrector residual."

        else:

            action = "Carga del corrector residual previamente entrenado."

        self._placeholder(
            "residual_model",
            action,
        )

    # -------------------------------------------------------------------------

    def _stage_corrected_prediction(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Aplica la corrección residual:

            y_final = y_base + residual_predicho
        """

        self._placeholder(
            "corrected_prediction",
            "Aplicación del corrector residual.",
        )

    # -------------------------------------------------------------------------

    def _stage_evaluation(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Calcula las métricas configuradas.
        """

        self._placeholder(
            "evaluation",
            "Evaluación de predicciones.",
        )

    # -------------------------------------------------------------------------

    def _stage_visualization(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Genera gráficos HTML/SVG habilitados en config.yaml.
        """

        self._placeholder(
            "visualization",
            "Generación de gráficos.",
        )

    # -------------------------------------------------------------------------

    def _stage_save_results(
        self,
        context: PipelineContext,
    ) -> None:
        """
        Guarda modelos, métricas, predicciones y configuración.
        """

        self._placeholder(
            "save_results",
            "Guardado de resultados.",
        )

    # =========================================================================
    # PLACEHOLDER
    # =========================================================================

    @staticmethod
    def _placeholder(
        stage: str,
        description: str,
    ) -> None:
        """
        Mensaje temporal utilizado mientras construimos cada módulo.

        Se eliminará progresivamente cuando las etapas tengan implementación
        real.
        """

        print(
            f"  [pendiente] {stage}: {description}"
        )


# =============================================================================
# FUNCIÓN DE ALTO NIVEL
# =============================================================================


def run_pipeline(
    config_path: str = "config.yaml",
) -> PipelineContext:
    """
    Carga la configuración y ejecuta el pipeline.

    Esta será una de las funciones principales de entrada al sistema.

    Flujo
    -----

        config.yaml
            ↓
        load_and_validate_config()
            ↓
        create_pipeline_context()
            ↓
        PipelineRunner
            ↓
        run()
            ↓
        PipelineContext final

    Parameters
    ----------
    config_path : str
        Archivo de configuración.

    Returns
    -------
    PipelineContext
        Contexto final de la ejecución.
    """

    config = load_and_validate_config(
        config_path
    )

    context = create_pipeline_context(
        config
    )

    runner = PipelineRunner(
        context
    )

    return runner.run()