"""
Configuración del chatbot: rutas y modelos.

El generador se elige con la variable de entorno GENERADOR:
    ollama -> modelo local con Ollama (por defecto)
    claude -> API de Anthropic (requiere la variable ANTHROPIC_API_KEY)
"""

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# Semilla = número de equipo
NUMERO_EQUIPO = 1

# Rutas
RUTA_CORPUS = RAIZ / "data" / "corpus_resenas.csv"        # exportado de MongoDB
DIR_EMBEDDINGS = RAIZ / "data" / "embeddings_cache"       # embeddings del RAG
DIR_RESULTADOS = RAIZ / "data" / "results"
DIR_MODELOS = RAIZ / "models"                             # modelo fine-tuneado

# Modelo de embeddings del RAG
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-small"

# Generador
GENERADOR = os.environ.get("GENERADOR", "ollama")
# qwen3:4b-instruct responde directo; qwen3:4b (versión "thinking") siempre razona antes
# de responder y en CPU tarda varios minutos. Se descarga con: ollama pull qwen3:4b-instruct
MODELO_OLLAMA = os.environ.get("MODELO_OLLAMA", "qwen3:4b-instruct")

# Resultados del chatbot (entregable: resultados/metricas.json)
RUTA_METRICAS = RAIZ / "resultados" / "metricas.json"
MODELO_CLAUDE = os.environ.get("MODELO_CLAUDE", "claude-haiku-5-5")
