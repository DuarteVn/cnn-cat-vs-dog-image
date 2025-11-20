from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf
import gradio as gr


IMG_SIZE = (180, 180)
MODEL_PATH = Path("model.h5")
CLASS_NAMES_FILE = Path("class_names.txt")

# Tentar ler o mapeamento de classes do arquivo, senão usar padrão
CLASS_NAMES = ["Cat", "Dog"]
if CLASS_NAMES_FILE.exists():
    with open(CLASS_NAMES_FILE, "r") as f:
        lines = f.readlines()
        if len(lines) >= 2:
            # Formato: "Label 0: Cat" -> extrair "Cat"
            class_0 = lines[0].split(":")[-1].strip()
            class_1 = lines[1].split(":")[-1].strip()
            CLASS_NAMES = [class_0, class_1]
            print(f"Classes carregadas do arquivo: {CLASS_NAMES}")
else:
    print(f"Arquivo '{CLASS_NAMES_FILE}' não encontrado. Usando mapeamento padrão: {CLASS_NAMES}")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo '{MODEL_PATH}' não encontrado. Rode primeiro: python train.py"
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    return model


MODEL = load_model()
print(f"Modelo carregado. Mapeamento: Label 0 = {CLASS_NAMES[0]}, Label 1 = {CLASS_NAMES[1]}")


def preprocess_image(image: Image.Image):
    img = image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img, dtype="float32")
    img_array = np.expand_dims(img_array, axis=0)  # (1, H, W, 3)
    return img_array


def classify(image: Image.Image):
    if image is None:
        return {CLASS_NAMES[0]: 0.0, CLASS_NAMES[1]: 0.0}

    img_array = preprocess_image(image)
    preds = MODEL.predict(img_array, verbose=0)
    score = preds[0][0]

    # score próximo de 0 = primeira classe (geralmente Cat)
    # score próximo de 1 = segunda classe (geralmente Dog)
    probs = {
        CLASS_NAMES[0]: float(1 - score),  # Probabilidade de ser a primeira classe
        CLASS_NAMES[1]: float(score),      # Probabilidade de ser a segunda classe
    }
    return probs


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Upload uma imagem de gato ou cachorro"),
    outputs=gr.Label(num_top_classes=2, label="Predição"),
    title="Classificador Gato vs Cachorro (Keras)",
    description=(
        "Modelo CNN treinado no dataset PetImages (Microsoft Cats vs Dogs). "
        "Arraste uma foto e veja a probabilidade de ser gato ou cachorro."
    ),
    allow_flagging="never",
    examples=None,
)


if __name__ == "__main__":
    demo.launch()


