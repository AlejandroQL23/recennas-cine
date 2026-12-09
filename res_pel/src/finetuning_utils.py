"""
Fine-tuning del clasificador de polaridad
---------------------------------------------------
Datos -> división 70/15/15 -> tokenización -> Trainer -> evaluación

Se reentrena DistilBETO para clasificar cada reseña como negativa (1-4),
intermedia (5-6) o positiva (7-10). Se compara con dos referencias:
un clasificador zero-shot (sin entrenamiento) y Word2Vec + Logistic Regression.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import config  # noqa: E402

ETIQUETAS = ["negativa", "intermedia", "positiva"]
ETIQUETA_A_ID = {e: i for i, e in enumerate(ETIQUETAS)}

MODELO_BASE = "dccuchile/distilbert-base-spanish-uncased"   # DistilBETO
MODELO_ZERO_SHOT = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"   # NLI multilingüe
RUTA_MODELO = config.DIR_MODELOS / "distilbeto_polaridad"
RUTA_W2V = config.DIR_RESULTADOS / "embeddings_word2vec.npz"   # del Proyecto 2 (notebook 07)

MAX_TOKENS = 512


# ---------------------------------------------------------------------------
# Datos

def cargar_datos(n_por_clase, semilla):
    """
    Muestra balanceada del corpus: n_por_clase reseñas de cada polaridad.
    Se balancea porque en el corpus casi 2 de cada 3 reseñas son positivas.
    1000 por cada una -> definido en el .ipynb
    """
    corpus = pd.read_csv(config.RUTA_CORPUS)
    datos = (corpus.groupby("polaridad", group_keys=False)
             .apply(lambda g: g.sample(n=min(n_por_clase, len(g)), random_state=semilla)))
    datos = datos[["id_resena", "texto_es", "polaridad", "origen_texto", "titulo_obra",
                   "genero_principal"]].reset_index(drop=True)
    datos["label"] = datos["polaridad"].map(ETIQUETA_A_ID)
    return datos


def dividir(datos, semilla):
    """División train / validation / test 70/15/15, estratificada por polaridad."""
    train, resto = train_test_split(datos, test_size=0.30, stratify=datos["label"],
                                    random_state=semilla)
    val, test = train_test_split(resto, test_size=0.50, stratify=resto["label"],
                                 random_state=semilla)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def tokenizar(df, tokenizer):
    """
    Lista con una entrada por reseña (input_ids, attention_mask, label),
    truncada a 512 tokens. El Trainer la usa como dataset.
    """
    tokens = tokenizer(df["texto_es"].tolist(), truncation=True, max_length=MAX_TOKENS)
    return [{"input_ids": ids, "attention_mask": mascara, "label": etiqueta}
            for ids, mascara, etiqueta in zip(tokens["input_ids"], tokens["attention_mask"],
                                              df["label"])]


# ---------------------------------------------------------------------------
# Entrenamiento

def calcular_metricas(eval_pred):
    """Métricas que el Trainer calcula sobre validation en cada época."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro")}


def entrenar(train, val, semilla, epocas=3, batch=8, tasa_aprendizaje=2e-5):
    """
    Fine-tuning de DistilBETO con el Trainer de Hugging Face.

    train, val: DataFrames de entrenamiento y validación (columnas texto_es y label)
    semilla: número de equipo, para que el resultado sea reproducible
    epocas: veces que se recorre todo el train (el enunciado permite máximo 3)
    batch: cuántas reseñas se procesan juntas en cada paso
    tasa_aprendizaje: qué tan grandes son los ajustes; 2e-5 es el valor típico en fine-tuning
    """
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(semilla)                                    # mismo azar en cada ejecución (reproducible)
    tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODELO_BASE,
        num_labels=len(ETIQUETAS),                       # 3 salidas: una por polaridad
        id2label=dict(enumerate(ETIQUETAS)),             # número -> nombre (0 -> "negativa")
        label2id=ETIQUETA_A_ID)                          # nombre -> número ("negativa" -> 0)

    argumentos = TrainingArguments(
        output_dir=str(config.DIR_MODELOS / "checkpoints"),  # carpeta de archivos temporales
        num_train_epochs=epocas,                         # veces que el modelo recorre todo el train
        per_device_train_batch_size=batch,               # reseñas por lote al entrenar
        per_device_eval_batch_size=batch,                # reseñas por lote al evaluar
        learning_rate=tasa_aprendizaje,                  # tamaño de cada ajuste de los pesos
        weight_decay=0.01,                               # castiga pesos grandes para evitar sobreajuste
        eval_strategy="epoch",                           # evalúa en validation al final de cada época
        save_strategy="no",                              # no guarda checkpoints intermedios
        logging_steps=50,                                # muestra el loss cada 50 lotes
        report_to="none",                                # sin herramientas externas de seguimiento
        seed=semilla,                                    # semilla del Trainer (orden de los lotes)
    )
    trainer = Trainer(
        model=modelo,                                    # DistilBETO con la capa de clasificación nueva
        args=argumentos,                                 # la configuración de arriba
        train_dataset=tokenizar(train, tokenizer),       # reseñas para aprender
        eval_dataset=tokenizar(val, tokenizer),          # reseñas para medir en cada época
        data_collator=DataCollatorWithPadding(tokenizer),   # rellena cada lote a su reseña más larga
        compute_metrics=calcular_metricas,               # accuracy y F1 macro en validation
    )
    trainer.train()
    return trainer, tokenizer


def guardar_modelo(trainer, tokenizer, ruta=RUTA_MODELO):
    """Guarda el modelo y el tokenizer en models/ con save_pretrained."""
    trainer.save_model(str(ruta))
    tokenizer.save_pretrained(str(ruta))


def cargar_clasificador(ruta=RUTA_MODELO):
    """Carga el modelo fine-tuneado guardado."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    modelo = AutoModelForSequenceClassification.from_pretrained(str(ruta))
    modelo.eval()
    return modelo, AutoTokenizer.from_pretrained(str(ruta))


def clasificar(textos, modelo, tokenizer, batch=16):
    """Polaridad predicha para cada texto."""
    import torch

    predicciones = []
    for inicio in range(0, len(textos), batch):
        entradas = tokenizer(list(textos[inicio:inicio + batch]), truncation=True,
                             max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = modelo(**entradas).logits
        predicciones += [ETIQUETAS[i] for i in logits.argmax(dim=-1).tolist()]
    return predicciones


def clasificar_con_confianza(texto, modelo, tokenizer):
    """Polaridad predicha para un texto y su probabilidad."""
    import torch

    entradas = tokenizer(texto, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    with torch.no_grad():
        probabilidades = torch.softmax(modelo(**entradas).logits, dim=-1)[0]
    i = int(probabilidades.argmax())
    return ETIQUETAS[i], float(probabilidades[i])


# ---------------------------------------------------------------------------
# Referencias

def baseline_zero_shot(textos):
    """
    Clasificador zero-shot: un modelo NLI decide qué hipótesis es más probable
    ("El sentimiento de esta reseña es positiva/intermedia/negativa") sin haber
    visto ninguna reseña etiquetada.
    """
    from transformers import pipeline

    clasificador = pipeline("zero-shot-classification", model=MODELO_ZERO_SHOT)
    resultados = clasificador(list(textos), candidate_labels=ETIQUETAS,
                              hypothesis_template="El sentimiento de esta reseña es {}.",
                              truncation=True)
    return [r["labels"][0] for r in resultados]


def baseline_proyecto2(train, test, semilla):
    """
    Mejor clasificador del Proyecto 2: promedio Word2Vec de cada reseña +
    Logistic Regression, entrenado y evaluado con la misma división.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    datos = np.load(RUTA_W2V)
    vectores = dict(zip(datos["ids"].astype(int), datos["vectores"]))
    X_train = np.array([vectores[i] for i in train["id_resena"]])
    X_test = np.array([vectores[i] for i in test["id_resena"]])

    escalador = StandardScaler().fit(X_train)
    modelo = LogisticRegression(max_iter=2000, random_state=semilla)
    modelo.fit(escalador.transform(X_train), train["polaridad"])
    return list(modelo.predict(escalador.transform(X_test)))


# ---------------------------------------------------------------------------
# Evaluación

def evaluar(test, predicciones):
    """Accuracy y F1 macro en todo el test y desagregados por origen_texto."""
    test = test.assign(prediccion=predicciones)
    filas = []
    for grupo, partes in [("todas", test)] + list(test.groupby("origen_texto")):
        filas.append({"reseñas": grupo, "n": len(partes),
                      "accuracy": accuracy_score(partes["polaridad"], partes["prediccion"]),
                      "f1_macro": f1_score(partes["polaridad"], partes["prediccion"],
                                           average="macro", labels=ETIQUETAS, zero_division=0)})
    return pd.DataFrame(filas)
