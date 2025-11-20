import os
from pathlib import Path

import tensorflow as tf


DATA_DIR = Path("PetImages")
IMG_SIZE = (180, 180)
BATCH_SIZE = 32
EPOCHS = 8


def get_datasets():
    
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Folder '{DATA_DIR}' not found."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
    )

    # Verificar ordem das classes (importante para mapeamento correto)
    class_names = train_ds.class_names
    print(f"Classes detectadas (ordem): {class_names}")
    print(f"Label 0 = {class_names[0]}, Label 1 = {class_names[1]}")

    # Data augmentation para melhorar generalização
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    # Aplicar augmentation apenas no treino
    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))

    # Alguns arquivos JPEG podem estar corrompidos; ignoramos erros de leitura
    train_ds = train_ds.apply(tf.data.experimental.ignore_errors())
    val_ds = val_ds.apply(tf.data.experimental.ignore_errors())

    # Optimization
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names


def build_model():
    # CNN melhorada com mais capacidade e regularização
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Rescaling(1.0 / 255, input_shape=(*IMG_SIZE, 3)),
            # Primeiro bloco convolucional
            tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.25),
            # Segundo bloco
            tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.25),
            # Terceiro bloco
            tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.25),
            # Classificação
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(1, activation="sigmoid"),  # 0=Cat, 1=Dog
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_and_save():
    #the name of the function is self-explanatory
    print("Loading datasets...")
    train_ds, val_ds, class_names = get_datasets()

    model = build_model()
    model.summary()

    # Callback para salvar o melhor modelo baseado em val_accuracy
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        "model.h5",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )

    # Early stopping para evitar overfitting
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    print("Training model...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop],
    )

    # print the final metrics
    train_acc = history.history.get("accuracy", [None])[-1]
    val_acc = history.history.get("val_accuracy", [None])[-1]
    val_loss = history.history.get("val_loss", [None])[-1]
    
    print(f"\n{'='*50}")
    print(f"Training accuracy: {train_acc:.4f}")
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"{'='*50}")

    # Salvar novamente para garantir (caso o callback não tenha salvado)
    print("Saving model to 'model.h5'...")
    model.save("model.h5")
    print("Model saved successfully!")
    
    # Salvar informações das classes em um arquivo de texto para referência
    with open("class_names.txt", "w") as f:
        f.write(f"Label 0: {class_names[0]}\n")
        f.write(f"Label 1: {class_names[1]}\n")
    print(f"Class mapping saved to 'class_names.txt'")


if __name__ == "__main__":
    train_and_save()


