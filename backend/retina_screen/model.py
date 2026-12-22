"""Model architectures. Both output a single sigmoid: P(Disease_Risk = 1)."""

import keras
from keras import layers


def _augmentation() -> keras.Sequential:
    # Active only in training mode; a no-op at inference.
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.2),
            layers.RandomTranslation(0.2, 0.2),
        ],
        name="augmentation",
    )


def build_simple_cnn(size: int) -> keras.Model:
    return keras.Sequential(
        [
            keras.Input((size, size, 3)),
            _augmentation(),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="simple_cnn",
    )


def build_vgg16(size: int) -> keras.Model:
    """Frozen ImageNet VGG16 with a small trainable head."""
    base = keras.applications.VGG16(
        weights="imagenet", include_top=False, input_shape=(size, size, 3)
    )
    base.trainable = False

    inputs = keras.Input((size, size, 3))
    x = _augmentation()(inputs)
    # Inputs are in [0, 1]; VGG16 expects its own caffe-style preprocessing.
    x = keras.applications.vgg16.preprocess_input(x * 255.0)
    x = base(x, training=False)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="vgg16")


ARCHITECTURES = {"simple-cnn": build_simple_cnn, "vgg16": build_vgg16}


def build_model(arch: str, size: int, learning_rate: float = 1e-4) -> keras.Model:
    model = ARCHITECTURES[arch](size)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model
