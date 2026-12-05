
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "ml" / "data" / "wlasl_3_signs.npz"

EPOCHS = 100
BATCH_SIZE = 4
FOLDS = 5
RANDOM_STATE = 42

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("\nLoading dataset...")

data = np.load(DATASET_PATH, allow_pickle=True)

X = data["X"].astype(np.float32)
raw_labels = data["y"]

encoder = LabelEncoder()
y = encoder.fit_transform(raw_labels)

class_names = encoder.classes_

print("Dataset shape:", X.shape)
print("Classes:", list(class_names))
print("Total videos:", len(X))

# --------------------------------------------------
# MODEL BUILDER
# --------------------------------------------------

def build_model():

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(30, 171)),

        tf.keras.layers.LSTM(32),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(16, activation="relu"),

        tf.keras.layers.Dense(
            len(class_names),
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# --------------------------------------------------
# 5-FOLD CROSS-VALIDATION
# --------------------------------------------------

skf = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

all_true = []
all_predictions = []
fold_accuracies = []

for fold, (train_indices, test_indices) in enumerate(
    skf.split(X, y), start=1
):

    print("\n" + "=" * 55)
    print(f"FOLD {fold}/{FOLDS}")
    print("=" * 55)

    # Separate this fold's test data.
    X_train_full = X[train_indices]
    y_train_full = y[train_indices]

    X_test = X[test_indices]
    y_test = y[test_indices]

    # Create an internal validation set for early stopping.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        stratify=y_train_full,
        random_state=RANDOM_STATE + fold
    )

    print("Training videos:", len(X_train))
    print("Validation videos:", len(X_val))
    print("Testing videos:", len(X_test))

    # Calculate class weights using training data only.
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(cls): float(weight)
        for cls, weight in zip(classes, weights)
    }

    # Build a fresh model for this fold.
    tf.keras.backend.clear_session()
    model = build_model()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.00001
        )
    ]

    # Train.
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0
    )

    # Evaluate on this fold's unseen test videos.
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

    fold_accuracies.append(accuracy)

    all_true.extend(y_test)
    all_predictions.extend(predicted_labels)

    print(f"Fold {fold} accuracy: {accuracy * 100:.2f}%")

    print("\nFold predictions:")
    for actual, predicted in zip(y_test, predicted_labels):
        print(
            f"Actual: {class_names[actual]:12s} "
            f"| Predicted: {class_names[predicted]}"
        )


# --------------------------------------------------
# OVERALL RESULTS
# --------------------------------------------------

all_true = np.array(all_true)
all_predictions = np.array(all_predictions)

print("\n" + "=" * 55)
print("CROSS-VALIDATION RESULTS")
print("=" * 55)

for i, accuracy in enumerate(fold_accuracies, start=1):
    print(f"Fold {i}: {accuracy * 100:.2f}%")

print("\nMean fold accuracy:",
      f"{np.mean(fold_accuracies) * 100:.2f}%")

print("Accuracy standard deviation:",
      f"{np.std(fold_accuracies) * 100:.2f}%")

print("\nOverall out-of-fold accuracy:",
      f"{accuracy_score(all_true, all_predictions) * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        all_true,
        all_predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
)

print("Confusion Matrix:")

print(
    confusion_matrix(
        all_true,
        all_predictions,
        labels=np.arange(len(class_names))
    )
)

print("\nCross-validation completed.")
