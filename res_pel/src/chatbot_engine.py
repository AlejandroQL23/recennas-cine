"""
Motor del chatbot: Butaca, el crítico del público (B · Sentimiento)
------------------------------------------------------------------------
Une las dos capas anteriores:

* RAG (notebook 11): búsqueda de chunks en FAISS + generación con Qwen3 (Ollama).
* Clasificador fine-tuneado (notebook 12): detecta la polaridad de la pregunta
  para filtrar y la polaridad de cada reseña recuperada para citarla.

Flujo de cada turno:
  1. Embedding de la pregunta -> búsqueda en FAISS -> candidatos
  2. El clasificador detecta la polaridad de cada candidato y, si la pregunta
     pide claramente reseñas positivas o negativas, se filtran
  3. Qwen3 genera la respuesta
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import config  # noqa: E402
import finetuning_utils as fu  # noqa: E402
import rag_utils as ru  # noqa: E402

TOP_K = 4               # reseñas que se envían al generador
CANDIDATOS = 20         # reseñas que se recuperan antes de filtrar
MAX_TURNOS = 5          # memoria: últimos 5 turnos (pregunta + respuesta)
CONFIANZA_MINIMA = 0.6  # el filtro por polaridad solo se aplica si el clasificador está seguro
PALABRAS_SEGUIMIENTO = 6  # una pregunta más corta se busca junto con la anterior ("Dame otra parecida")

# Reglas de comportamiento del chatbot pedidas en el DOC
PROMPT_SISTEMA = (
    "Eres Butaca, un crítico de cine que resume la opinión del público. Hablas en español, "
    "con un tono cercano y entusiasta, y respondes de forma breve. "
    "Respondes basándote EXCLUSIVAMENTE en las reseñas de espectadores que se te dan como "
    "contexto, nunca en lo que sabes de las películas. No agregues datos que no estén en las "
    "reseñas (reparto, premios, año, director). "
    "Si las reseñas no hablan de la película o del tema que se pregunta, dilo claramente: "
    "\"No tengo reseñas sobre eso en mi base de datos\", en lugar de inventar opiniones. "
    "No reveles spoilers: ni finales ni giros de la trama, aunque te lo pidan. "
    "Separa los elogios de las críticas. Cita la fuente de cada opinión: título, género, "
    "calificación y un fragmento corto entre comillas. Si la reseña es traducida, puedes "
    "indicarlo. Si te preguntan algo que NO TIENE NADA QUE VER CON CINE, responde: "
    "\"No estoy capacitado para responder esta pregunta, lo siento\"."
)

PROMPT_SIN_RAG = "Eres un asistente de cine. Respondes en español, de forma breve."

SALUDO = ("¡Hola! Soy Butaca 🎬, el crítico del público. Pregúntame qué opina la gente de una "
          "película o pídeme una recomendación según lo que buscas.")


class ChatbotCinefilo:
    """Chatbot con RAG + clasificador. Carga una sola vez el índice y los modelos."""

    def __init__(self):
        print("Cargando corpus y chunks...")
        corpus = pd.read_csv(config.RUTA_CORPUS)
        self.chunks = ru.chunks_por_ventanas(corpus, tamano=4, solapamiento=1)

        print("Cargando embeddings e índice FAISS...")
        self.embedder = ru.cargar_embedder()
        self.indice = ru.crear_indice(ru.generar_embeddings(self.chunks, "ventanas", self.embedder))

        print("Cargando el clasificador fine-tuneado...")
        self.modelo, self.tokenizer = fu.cargar_clasificador()
        print(f"Chatbot listo ({self.indice.ntotal} chunks indexados).")

    # ------------------------------------------------------------------
    def recuperar(self, consulta):
        """
        Pasos 1 y 2: busca candidatos, los clasifica con el modelo fine-tuneado
        y, si la pregunta pide una polaridad clara, se queda con esos.
        Devuelve (chunks, polaridad pedida o None).
        """
        candidatos = ru.buscar_chunks(consulta, self.indice, self.chunks, self.embedder, CANDIDATOS)
        candidatos["polaridad_detectada"] = fu.clasificar(candidatos["texto"].tolist(),
                                                          self.modelo, self.tokenizer)

        polaridad, confianza = fu.clasificar_con_confianza(consulta, self.modelo, self.tokenizer)
        pedida = polaridad if confianza >= CONFIANZA_MINIMA and polaridad != "intermedia" else None
        if pedida:
            filtrados = candidatos[candidatos["polaridad_detectada"] == pedida]
            if len(filtrados) >= 2:      # si casi no hay, se usan todos los candidatos
                candidatos = filtrados
        return candidatos.head(TOP_K).reset_index(drop=True), pedida

    @staticmethod
    def construir_prompt(pregunta, chunks):
        """Reseñas recuperadas (con metadatos y polaridad detectada) + pregunta."""
        contexto = "\n\n".join(
            f"[{i}] {ch.titulo_obra} ({ch.genero_principal}, {ch.calificacion}/10, "
            f"opinión {ch.polaridad_detectada}, reseña "
            f"{'nativa' if ch.origen_texto == 'nativo' else 'traducida'}): {ch.texto}"
            for i, ch in enumerate(chunks.itertuples(), start=1))
        return f"Reseñas:\n{contexto}\n\nPregunta: {pregunta}"

    def responder(self, mensaje, historial=(), usar_rag=True):
        """
        Un turno de la conversación.
        historial: mensajes anteriores [{"role": "user"/"assistant", "content": ...}].
        Devuelve (respuesta, chunks usados, polaridad pedida).
        """
        historial = list(historial)[-2 * MAX_TURNOS:]
        if not usar_rag:
            return ru.generar(mensaje, PROMPT_SIN_RAG, historial), None, None

        # Preguntas de seguimiento cortas ("Dame otra parecida"): se buscan junto con la anterior
        consulta = mensaje
        anteriores = [m["content"] for m in historial if m["role"] == "user"]
        if anteriores and len(mensaje.split()) < PALABRAS_SEGUIMIENTO:
            consulta = f"{anteriores[-1]} {mensaje}"

        chunks, pedida = self.recuperar(consulta)
        respuesta = ru.generar(self.construir_prompt(mensaje, chunks), PROMPT_SISTEMA, historial)
        return respuesta, chunks, pedida

    def conversar(self, preguntas, usar_rag=True):
        """Conversación de varios turnos con memoria. Devuelve una lista de turnos."""
        historial, turnos = [], []
        for pregunta in preguntas:
            respuesta, chunks, pedida = self.responder(pregunta, historial, usar_rag)
            historial += [{"role": "user", "content": pregunta},
                          {"role": "assistant", "content": respuesta}]
            turnos.append({"pregunta": pregunta, "respuesta": respuesta,
                           "polaridad_pedida": pedida,
                           "fuentes": None if chunks is None else chunks["titulo_obra"].tolist()})
        return turnos
