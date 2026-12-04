import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers


BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "PlantVillage"
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"
LABELS_PATH = MODEL_DIR / "class_names.json"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 1
EPOCHS = 10
SEED = 123


def main():
    print("=" * 50)
    print("PlantCare AI - CNN Model Training")
    print("=" * 50)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
        label_mode="int"
    )

    class_names = dataset.class_names
    number_of_classes = len(class_names)

    if number_of_classes < 2:
        raise ValueError(
            "Please create at least two disease class folders."
        )

    print("\nClasses detected:")

    for name in class_names:
        print("-", name)

    print("\nNumber of classes:", number_of_classes)

    image_count = sum(
        1
        for path in DATASET_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in (
            ".jpg",
            ".jpeg",
            ".png",
            ".webp"
        )
    )

    print("Images found:", image_count)

    if image_count < number_of_classes:
        raise ValueError(
            "Some class folders do not contain images."
        )

    with open(LABELS_PATH, "w", encoding="utf-8") as label_file:
        json.dump(class_names, label_file, indent=4)

    print("\nClass names saved successfully.")

    def preprocess(images, labels):
        images = tf.cast(images, tf.float32)
        images = images / 127.5 - 1.0
        return images, labels

    dataset = dataset.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10)
        ],
        name="image_augmentation"
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = layers.Input(
        shape=(224, 224, 3),
        name="leaf_image"
    )

    x = augmentation(inputs)

    x = base_model(
        x,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.30)(x)

    outputs = layers.Dense(
        number_of_classes,
        activation="softmax",
        name="disease_prediction"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="PlantCare_CNN"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    print("\nStarting model training...")

    model.fit(
        dataset,
        epochs=EPOCHS,
        verbose=1
    )

    print("\nSaving trained model...")

    model.save(MODEL_PATH)

    print("\n" + "=" * 50)
    print("MODEL TRAINING FINISHED")
    print("=" * 50)

    print("Model saved to:", MODEL_PATH)
    print("Labels saved to:", LABELS_PATH)
    print("Model size:", MODEL_PATH.stat().st_size, "bytes")

    if MODEL_PATH.stat().st_size == 0:
        raise RuntimeError(
            "The saved model is empty. Please check the training output."
        )

    print("\nPlantCare AI model is ready to load.")


if __name__ == "__main__":
    main()