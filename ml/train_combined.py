
import random
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "ml" / "data" / "combined"

MODEL_DIR = PROJECT_ROOT / "ml" / "models"

MODEL_PATH = MODEL_DIR / "combined_lstm_sign_classifier.keras"

LABELS_PATH = MODEL_DIR / "combined_lstm_class_names.npy"

HISTORY_PATH = MODEL_DIR / "combined_training_history.csv"

RANDOM_STATE = 42

EPOCHS = 100
BATCH_SIZE = 4


# Reproducibility
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# --------------------------------------------------
# 2. LOAD PREDEFINED DATA SPLITS
# --------------------------------------------------

print("\nCTS EXPERIMENT C: COMBINED LSTM TRAINING")
print("=" * 60)


def load_split(name):
    path = DATA_DIR / f"{name}.npz"

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(str)

    if X.ndim != 3 or X.shape[1:] != (30, 171):
        raise ValueError(
            f"Unexpected feature shape in {name}: {X.shape}"
        )

    if len(X) != len(y):
        raise ValueError(
            f"X/y size mismatch in {name}"
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            f"Invalid feature values in {name}"
        )

    return X, y


print("\nLoading combined datasets...")

X_train, y_train_text = load_split("train")
X_val, y_val_text = load_split("val")
X_test, y_test_text = load_split("test")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# --------------------------------------------------
# 3. VALIDATE LABELS
# --------------------------------------------------

expected_labels = {"YES", "THANK YOU"}

for name, labels in [
    ("Training", y_train_text),
    ("Validation", y_val_text),
    ("Testing", y_test_text)
]:
    actual = set(labels.tolist())

    print(f"\n{name} labels:", actual)

    if actual != expected_labels:
        raise ValueError(
            f"{name} must contain YES and THANK YOU. "
            f"Found: {actual}"
        )


# --------------------------------------------------
# 4. ENCODE LABELS
# --------------------------------------------------

label_encoder = LabelEncoder()

label_encoder.fit(y_train_text)

class_names = label_encoder.classes_

y_train = label_encoder.transform(y_train_text)
y_val = label_encoder.transform(y_val_text)
y_test = label_encoder.transform(y_test_text)

num_classes = len(class_names)

print("\nEncoded classes:")

for index, name in enumerate(class_names):
    print(f"{name} = {index}")


# --------------------------------------------------
# 5. CLASS WEIGHTS
# --------------------------------------------------

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(
        np.unique(y_train),
        weights
    )
}

print("\nClass weights:")
print(class_weights)


# --------------------------------------------------
# 6. BUILD LSTM MODEL
# --------------------------------------------------

print("\nBuilding combined LSTM model...")

model = Sequential([
    Input(shape=(30, 171)),

    LSTM(32),

    Dropout(0.3),

    Dense(16, activation="relu"),

    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# --------------------------------------------------
# 7. TRAINING CALLBACKS
# --------------------------------------------------

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.00001
)


# --------------------------------------------------
# 8. TRAIN MODEL
# --------------------------------------------------

print("\nStarting combined LSTM training...")

history = model.fit(
    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=[
        early_stopping,
        reduce_lr
    ],

    shuffle=True,
    verbose=1
)


# --------------------------------------------------
# 9. EVALUATE ON UNSEEN TEST SET
# --------------------------------------------------

print("\nEvaluating on combined experiment test set...")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

predictions = model.predict(
    X_test,
    verbose=0
)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

accuracy = accuracy_score(
    y_test,
    predicted_labels
)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")


# --------------------------------------------------
# 10. CLASSIFICATION REPORT
# --------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predicted_labels,
        labels=np.arange(num_classes),
        target_names=class_names,
        zero_division=0
    )
)


# --------------------------------------------------
# 11. CONFUSION MATRIX
# --------------------------------------------------

print("\nConfusion Matrix:")

matrix = confusion_matrix(
    y_test,
    predicted_labels,
    labels=np.arange(num_classes)
)

print(matrix)


# --------------------------------------------------
# 12. SAVE MODEL AND RESULTS
# --------------------------------------------------

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model.save(MODEL_PATH)

np.save(
    LABELS_PATH,
    class_names
)

with open(
    HISTORY_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "loss",
        "accuracy",
        "val_loss",
        "val_accuracy"
    ])

    for index in range(
        len(history.history["loss"])
    ):
        writer.writerow([
            index + 1,
            history.history["loss"][index],
            history.history["accuracy"][index],
            history.history["val_loss"][index],
            history.history["val_accuracy"][index]
        ])


# --------------------------------------------------
# 13. TRAINING SUMMARY
# --------------------------------------------------

print("\nEXPERIMENT C SUMMARY")
print("=" * 60)

print("Training clips:", len(X_train))
print("Validation clips:", len(X_val))
print("Testing clips:", len(X_test))

print(
    "Epochs completed:",
    len(history.history["loss"])
)

print(
    f"Test accuracy: {accuracy * 100:.2f}%"
)

print("\nSaved model:", MODEL_PATH)
print("Saved labels:", LABELS_PATH)
print("Saved training history:", HISTORY_PATH)

print("\nExperiment C training completed!")
