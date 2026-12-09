"""
Chatbot cinéfilo con Plotly Dash: Butaca, el crítico del público.

Se lanza con:
    python app/chatbot_app.py
y se abre http://127.0.0.1:8051 en el navegador.

Requisitos: Ollama abierto con el modelo descargado (ollama pull qwen3:4b-instruct),
los embeddings del notebook 11 y el modelo fine-tuneado del notebook 12.
"""

import sys
from pathlib import Path

from dash import Dash, Input, Output, State, callback, html
from dash_chat import ChatComponent

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import chatbot_engine as ce  # noqa: E402

# 1. El índice FAISS y los modelos se cargan una sola vez, al iniciar la app
bot = ce.ChatbotCinefilo()

# 2. Estilo (mismos colores que el dashboard del Proyecto 2)
AZUL_OSCURO = "#1f2a44"
ACENTO = "#e8554e"
FONDO = "#f4f6f9"
COLOR_POLARIDAD = {"positiva": "#55A868", "intermedia": "#DD8452", "negativa": "#C44E52"}

TARJETA = {"backgroundColor": "white", "borderRadius": "10px", "padding": "15px",
           "marginBottom": "20px", "boxShadow": "0 2px 6px rgba(0, 0, 0, 0.1)"}
TITULO_SECCION = {"color": AZUL_OSCURO, "borderLeft": f"5px solid {ACENTO}",
                  "paddingLeft": "10px", "marginTop": "0"}
BOTON = {"backgroundColor": AZUL_OSCURO, "color": "white", "border": "none",
         "borderRadius": "6px", "padding": "8px 14px", "cursor": "pointer", "width": "100%"}



def nuevo_chat():
    """
    Componente de chat vacío. dash-chat no permite vaciar los mensajes desde
    Python, así que para empezar una conversación nueva se crea otro componente.
    """
    return ChatComponent(
        id="chat", messages=[], fill_height=True, fill_width=True, typing_indicator="dots",
        input_placeholder="Escribe tu pregunta sobre cine...",
        user_bubble_style={"backgroundColor": AZUL_OSCURO, "color": "white"},
        container_style={"height": "100%"},
    )


def etiqueta(texto, color):
    """Pastilla de color para la polaridad."""
    return html.Span(texto, style={"backgroundColor": color, "color": "white", "borderRadius": "10px",
                                   "padding": "1px 8px", "fontSize": "12px"})


def tarjetas_fuentes(chunks, pedida):
    """Reseñas recuperadas por el RAG que se usaron para la última respuesta."""
    elementos = []
    if pedida:
        elementos.append(html.P(["Filtro del clasificador: solo opiniones ",
                                 etiqueta(pedida, COLOR_POLARIDAD[pedida])]))
    for ch in chunks.itertuples():
        origen = "reseña nativa" if ch.origen_texto == "nativo" else "reseña traducida"
        texto = ch.texto if len(ch.texto) <= 300 else ch.texto[:300] + "…"
        elementos.append(html.Div(style={"borderLeft": f"4px solid {COLOR_POLARIDAD[ch.polaridad_detectada]}",
                                         "padding": "6px 10px", "marginBottom": "12px"}, children=[
            html.B(ch.titulo_obra),
            html.Div([f"{ch.genero_principal} · {ch.calificacion}/10 · {origen} · similitud "
                      f"{ch.similitud:.2f} · ", etiqueta(ch.polaridad_detectada,
                                                         COLOR_POLARIDAD[ch.polaridad_detectada])],
                     style={"fontSize": "12px", "color": "gray", "margin": "3px 0"}),
            html.Div(f"“{texto}”", style={"fontSize": "13px"}),
        ]))
    return elementos


# 3. Diseño de la página
app = Dash(__name__, title="Butaca · Chatbot cinéfilo")
# dash-chat no tiene opción para quitar el botón de adjuntar archivos: se oculta con CSS
app.index_string = app.index_string.replace(
    "{%css%}", "{%css%}<style>.file-upload-button {display: none;}</style>")

app.layout = html.Div(style={"backgroundColor": FONDO, "minHeight": "100vh",
                             "fontFamily": "Segoe UI, Arial, sans-serif"}, children=[
    html.Div(style={"backgroundColor": AZUL_OSCURO, "color": "white", "padding": "18px 30px",
                    "display": "flex", "alignItems": "center", "gap": "15px"}, children=[
        html.H2("🎬 Butaca · el crítico del público", style={"margin": "0"}),
        html.Span("Línea B · Por sentimiento", style={"backgroundColor": ACENTO, "borderRadius": "12px",
                                                     "padding": "3px 12px", "fontSize": "14px"}),
    ]),
    html.Div(style={"display": "flex", "flexWrap": "wrap", "gap": "20px", "padding": "20px 30px"},
             children=[
        # Chat
        html.Div(style={**TARJETA, "flex": "3", "minWidth": "420px", "height": "75vh", "display": "flex",
                        "flexDirection": "column"}, children=[
            html.P(ce.SALUDO, style={"color": AZUL_OSCURO, "margin": "0 0 10px 0"}),
            html.Div(id="contenedor-chat", children=nuevo_chat(), style={"flex": "1", "minHeight": "0"}),
        ]),
        # Panel lateral
        html.Div(style={"flex": "2", "minWidth": "300px", "height": "75vh", "overflowY": "auto"},
                 children=[
            html.Div(style=TARJETA, children=[
                html.Button("Nueva conversación", id="reiniciar", style=BOTON),
            ]),
            html.Div(style=TARJETA, children=[
                html.H4("Reseñas consultadas", style=TITULO_SECCION),
                html.Div(id="fuentes", children=html.P(
                    "Aquí aparecen las reseñas que Butaca usó para responder.",
                    style={"color": "gray"})),
            ]),
        ]),
    ]),
])


# 4. Interacción
@callback(
    Output("chat", "messages"),
    Output("fuentes", "children"),
    Input("chat", "new_message"),
    State("chat", "messages"),
    prevent_initial_call=True,
)
def responder(nuevo, mensajes):
    """Un turno: el historial de la conversación es la lista de mensajes del chat."""
    mensajes = mensajes or []
    if not nuevo or not isinstance(nuevo.get("content"), str):
        return mensajes, None
    try:
        respuesta, chunks, pedida = bot.responder(nuevo["content"], mensajes)
        fuentes = tarjetas_fuentes(chunks, pedida)
    except Exception as error:     # por ejemplo, Ollama cerrado
        respuesta, fuentes = f"Lo siento, no pude generar la respuesta ({error}).", None
    # dash-chat ya muestra el mensaje del usuario; agrega solo el último mensaje del asistente
    return mensajes + [nuevo, {"role": "assistant", "content": respuesta}], fuentes


@callback(
    Output("contenedor-chat", "children"),
    Output("fuentes", "children", allow_duplicate=True),
    Input("reiniciar", "n_clicks"),
    prevent_initial_call=True,
)
def reiniciar(_):
    """Borra la memoria: la conversación vuelve a empezar con un chat vacío."""
    return nuevo_chat(), None


if __name__ == "__main__":
    print("Abrir http://127.0.0.1:8051 en el navegador")
    app.run(debug=False, port=8051)
