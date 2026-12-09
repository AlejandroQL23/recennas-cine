"""
Pipeline RAG (Retrieval-Augmented Generation)
----------------------------------------------
Corpus -> chunking -> embeddings -> índice FAISS -> búsqueda -> prompt -> LLM
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import config  # noqa: E402
import db_manager as dbm  # noqa: E402

# Metadatos que se conservan en cada chunk
METADATOS = ["id_resena", "titulo_obra", "genero_principal", "calificacion", "polaridad",
             "origen_texto"]


# ---------------------------------------------------------------------------
# Corpus

def exportar_corpus():
    """Exporta la colección de MongoDB a data/corpus_resenas.csv."""
    campos = METADATOS + ["texto_es", "tipo_obra", "fuente", "fecha_resena"]
    documentos = dbm.obtener_coleccion().find({}, {c: 1 for c in campos} | {"_id": 0})
    corpus = pd.DataFrame(list(documentos), columns=campos).sort_values("id_resena")
    corpus.to_csv(config.RUTA_CORPUS, index=False)
    return corpus.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Chunking

def dividir_oraciones(texto):
    """Separa un texto en oraciones."""
    return [o for o in re.split(r"(?<=[.!?])\s+", str(texto).strip()) if o]


def chunks_por_resena(corpus):
    """Estrategia 1: cada reseña completa es un chunk."""
    chunks = corpus[METADATOS].copy()
    chunks["texto"] = corpus["texto_es"]
    return chunks.reset_index(drop=True)


def chunks_por_ventanas(corpus, tamano=4, solapamiento=1):
    """Estrategia 2: ventanas de 'tamano' oraciones que se solapan en 'solapamiento' oraciones."""
    paso = tamano - solapamiento
    filas = []
    for _, resena in corpus.iterrows():
        oraciones = dividir_oraciones(resena["texto_es"])
        for inicio in range(0, max(len(oraciones) - solapamiento, 1), paso):
            fila = resena[METADATOS].to_dict()
            fila["texto"] = " ".join(oraciones[inicio:inicio + tamano])
            filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Embeddings (con caché en disco)

def cargar_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.MODELO_EMBEDDINGS)


def generar_embeddings(chunks, nombre, embedder):
    """
    Embeddings de los chunks. e5 necesita el prefijo "passage: ". Se antepone
    el título y el género para que las preguntas por una obra la encuentren.
    Se guardan en data/embeddings_cache/<nombre>.npy y, si ya existen, se cargan.
    """
    ruta = config.DIR_EMBEDDINGS / f"{nombre}.npy"
    if ruta.exists():
        print(f"Cargando {ruta.name} del caché")
        return np.load(ruta)

    textos = ("passage: " + chunks["titulo_obra"].astype(str) + " (" + chunks["genero_principal"]
              + "). " + chunks["texto"].astype(str)).tolist()
    embeddings = embedder.encode(textos, batch_size=32, show_progress_bar=True,
                                 convert_to_numpy=True).astype("float32")
    config.DIR_EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    np.save(ruta, embeddings)
    return embeddings


# ---------------------------------------------------------------------------
# Índice FAISS y búsqueda

def crear_indice(embeddings):
    """IndexFlatIP + normalize_L2: el producto interno es la similitud coseno."""
    import faiss

    vectores = embeddings.copy()
    faiss.normalize_L2(vectores)
    indice = faiss.IndexFlatIP(vectores.shape[1])
    indice.add(vectores)
    return indice


def buscar_chunks(pregunta, indice, chunks, embedder, top_k=5):
    """Los top_k chunks más parecidos a la pregunta (e5 necesita el prefijo "query: ")."""
    import faiss

    vector = embedder.encode(["query: " + pregunta], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(vector)
    similitudes, posiciones = indice.search(vector, top_k)
    resultado = chunks.iloc[posiciones[0]].copy()
    resultado.insert(0, "similitud", similitudes[0].round(4))
    return resultado.reset_index(drop=True)


def evaluar_busqueda(consultas, indice, chunks, embedder, top_k=5):
    """
    precision de cada consulta de prueba (consulta, campo, valor esperado):
    proporción de los k chunks recuperados que tienen el valor esperado.
    """
    filas = []
    for consulta, campo, esperado in consultas:
        recuperados = buscar_chunks(consulta, indice, chunks, embedder, top_k)
        filas.append({"consulta": consulta, "campo": campo,
                      "precision@k": (recuperados[campo] == esperado).mean(),
                      "% nativas": (recuperados["origen_texto"] == "nativo").mean() * 100})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Generación

PROMPT_SISTEMA = (
    "Eres un asistente de cine. Respondes en español, de forma breve, basándote "
    "EXCLUSIVAMENTE en las reseñas de espectadores que se te dan como contexto. "
    "No agregues datos que no estén en las reseñas (reparto, premios, año). "
    "Si las reseñas no tienen información sobre lo que se pregunta, dilo en lugar de inventar. "
    "No reveles spoilers: ni finales ni giros de la trama. "
    "Indica de qué película habla cada opinión. "
    "En caso de que ingrese una pregunta que NO TENGA NADA QUE VER CON CINE, debes de responder: No estoy capacitado para responder esta pregunta, lo siento"
)


def construir_prompt(pregunta, chunks):
    """Prompt con el contexto (chunks recuperados y sus metadatos) y la pregunta."""
    contexto = "\n\n".join(
        f"[{i}] {ch.titulo_obra} ({ch.genero_principal}, {ch.calificacion}/10, "
        f"reseña {'nativa' if ch.origen_texto == 'nativo' else 'traducida'}): {ch.texto}"
        for i, ch in enumerate(chunks.itertuples(), start=1))
    return f"Reseñas:\n{contexto}\n\nPregunta: {pregunta}"


def generar(prompt, sistema=PROMPT_SISTEMA, historial=()):
    """
    Respuesta del LLM: Ollama (local) o Claude (API), según config.GENERADOR.
    historial: turnos anteriores de la conversación ({"role", "content"}), opcional.
    """
    mensajes = list(historial) + [{"role": "user", "content": prompt}]
    if config.GENERADOR == "claude":
        import anthropic

        r = anthropic.Anthropic().messages.create(
            model=config.MODELO_CLAUDE, max_tokens=800, system=sistema, messages=mensajes)
        return r.content[0].text

    import ollama

    # num_predict: máximo de tokens de la respuesta. Sin ese límite el modelo
    # puede seguir generando texto durante muchos minutos en CPU.
    r = ollama.chat(model=config.MODELO_OLLAMA, think=False,
                    messages=[{"role": "system", "content": sistema}] + mensajes,
                    options={"num_predict": 400})
    # Qwen3 puede incluir su razonamiento entre <think> y </think>: se quita
    return re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.DOTALL).strip()


def sistema_rag(pregunta, indice, chunks, embedder, top_k=5):
    """RAG completo: 1) busca los chunks, 2) arma el prompt, 3) genera la respuesta."""
    recuperados = buscar_chunks(pregunta, indice, chunks, embedder, top_k)
    respuesta = generar(construir_prompt(pregunta, recuperados))
    return respuesta, recuperados
