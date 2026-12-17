"""
pipeline

Paquete encargado de orquestar la ejecución completa de Load_Forecast_API.

Este paquete no implementa directamente los algoritmos de procesamiento,
entrenamiento o evaluación. Su responsabilidad es coordinar los distintos
módulos del proyecto.

Flujo general
-------------

config
  ↓
PipelineContext
  ↓
PipelineRunner
  ↓
datos
  ↓
preprocesamiento
  ↓
features
  ↓
modelos
  ↓
evaluación
  ↓
visualización
  ↓
resultados

Uso recomendado
---------------

Para ejecutar directamente el pipeline:

    from pipeline import run_pipeline

    context = run_pipeline("config.yaml")

Para construir manualmente una ejecución:

    from config import load_and_validate_config
    from pipeline import (
        create_pipeline_context,
        PipelineRunner,
    )

    config = load_and_validate_config()

    context = create_pipeline_context(config)

    runner = PipelineRunner(context)

    context = runner.run()
"""

from __future__ import annotations

from pipeline.context import (
    PipelineContext,
    create_pipeline_context,
)

from pipeline.runner import (
    PipelineError,
    PipelineRunner,
    run_pipeline,
)


# =============================================================================
# INTERFAZ PÚBLICA DEL PAQUETE
# =============================================================================

__all__ = [

    # Contexto
    "PipelineContext",
    "create_pipeline_context",

    # Runner
    "PipelineRunner",
    "PipelineError",
    "run_pipeline",
]