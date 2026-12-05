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
MODELO_OLLAMA = os.environ.get("MODELO_OLLAMA", "qwen3:4b")    # qwen3:1.7b con 8 GB de RAM
MODELO_CLAUDE = os.environ.get("MODELO_CLAUDE", "claude-haiku-5-5")
