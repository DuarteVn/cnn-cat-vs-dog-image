import sys
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf
import gradio as gr

IMG_SIZE = (180, 180)
MODEL_PATH = Path("model.h5")
CLASS_NAMES = ["Cat", "Dog"]  


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File '{MODEL_PATH}' not found. Run first: python train.py"
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    return model


def prepare_image(image_path: Path):
    if not image_path.exists():
        raise FileNotFoundError(f"Image '{image_path}' not found.")

    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img, dtype="float32")

    # We don't normalize here, the model already has the Rescaling(1./255) layer
    img_array = np.expand_dims(img_array, axis=0)  # (1, H, W, 3)
    return img_array


def predict_image(image_path: str):
    image_path = Path(image_path)
    model = load_model()
    img_array = prepare_image(image_path)

    preds = model.predict(img_array)
    score = preds[0][0]

    # threshold 0.5 por conta da sigmóide
    if score < 0.5:
        predicted_label = CLASS_NAMES[0]  # Cat
        confidence = 1 - score
    else:
        predicted_label = CLASS_NAMES[1]  # Dog
        confidence = score

    print(f"Imagem: {image_path}")
    print(f"Predição: {predicted_label} (confiança ~ {confidence:.2f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python app.py CAMINHO_DA_IMAGEM")
        sys.exit(1)

    predict_image(sys.argv[1])


