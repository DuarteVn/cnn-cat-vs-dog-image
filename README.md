# 🐱🐶 Classificador CNN – Gatos vs Cachorros

Este projeto implementa uma **Convolutional Neural Network (CNN)** em TensorFlow/Keras para classificar imagens de **gatos** e **cachorros**, utilizando o dataset **PetImages**.

Inclui:

- Treinamento local (`train.py`)
- Inferência via linha de comando (`app.py`)
- Interface web interativa com **Gradio** (`app_gradio.py`)
- Deploy final no **Hugging Face Spaces** (modelo + demo)

---

## 🚀 Demo Online

👉 https://huggingface.co/spaces/duartevn/cnn-cat-vs-dog

---

## 📊 Resultados

- **Accuracy treino:** ~0.865  
- **Accuracy validação:** ~0.823  
- **Val Loss:** ~0.426  
- **Input:** imagens RGB 180×180  
- **Batch size:** 32  
- **Épocas:** 5  

---

## ⚠️ Imagens corrompidas no dataset

O dataset **PetImages** contém centenas de imagens JPEG corrompidas, gerando avisos como:
```
Corrupt JPEG data: XXX extraneous bytes before marker 0xd9
```

Para evitar travamentos no treinamento, foram usados:
```
train_ds = train_ds.apply(tf.data.experimental.ignore_errors())
val_ds = val_ds.apply(tf.data.experimental.ignore_errors())
```

Isso garante que:

- Imagens inválidas sejam ignoradas
- O treinamento prossiga normalmente
- A pipeline permaneça estável

## Tecnologias utilizadas

- Python 3.x
- TensorFlow / Keras
- NumPy
- Pillow
- Gradio
- Hugging Face Spaces

## Melhorias futuras

- Transfer learning com MobileNetV2 / EfficientNet
- Aumento de dados (data augmentation)
- Versão em PyTorch usando GPU

# Como rodar localmente
1. Criar ambiente
```
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

```

2. Estrutura esperada do dataset
```
cnn-image-classifier/
  PetImages/
    Cat/
    Dog/
```

3. Treinar o modelo
```
python train.py
```

4. Inferência via CLI
```
python app.py caminho/para/imagem.jpg
```


5. Demo Gradio local
```
python app_gradio.py
```

Interface disponível em:
http://127.0.0.1:7860

## Estrutura do Projeto
```
cnn-image-classifier/
├── app.py            # Inferência via CLI
├── app_gradio.py     # Interface web Gradio
├── requirements.txt
├── train.py          # Treino + salvamento do modelo
├── model.h5
└── PetImages/    
```