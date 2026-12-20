"""
model.py
========
Deep Learning ANN for CSAT score classification (1-5).

Architecture
------------
Input  → BatchNorm → [Dense(512) → BN → ReLU → Dropout(0.4)]
       → [Dense(256) → BN → ReLU → Dropout(0.3)]
       → [Dense(128) → BN → ReLU → Dropout(0.2)]
       → [Dense(64)  → ReLU]
       → Output Dense(5, softmax)

Author : Senior Deep Learning / NLP Engineer
"""

import os
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Reproducibility ────────────────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

NUM_CLASSES  = 5       # CSAT scores 1-5
BATCH_SIZE   = 256
EPOCHS       = 50
PATIENCE     = 8       # early stopping patience
LR_INITIAL   = 1e-3
LR_MIN       = 1e-5
MODEL_PATH   = "../models/csat_ann_model.keras"


# ---------------------------------------------------------------------------
# 1. LABEL PREPARATION
# ---------------------------------------------------------------------------

def prepare_labels(y: np.ndarray) -> tuple:
    """
    Convert CSAT scores (1-5) to zero-indexed integer classes (0-4)
    and one-hot vectors.

    Returns
    -------
    (y_int, y_onehot)
    """
    y_int    = (y - 1).astype(np.int32)          # 1-5  →  0-4
    y_onehot = keras.utils.to_categorical(y_int, num_classes=NUM_CLASSES)
    return y_int, y_onehot


# ---------------------------------------------------------------------------
# 2. CLASS WEIGHTS
# ---------------------------------------------------------------------------

def get_class_weights(y_int: np.ndarray) -> dict:
    """Compute balanced class weights to handle class imbalance."""
    classes = np.arange(NUM_CLASSES)
    weights = compute_class_weight("balanced", classes=classes, y=y_int)
    cw_dict = {i: w for i, w in enumerate(weights)}
    print("[MODEL] Class weights:", {k: f"{v:.2f}" for k, v in cw_dict.items()})
    return cw_dict


# ---------------------------------------------------------------------------
# 3. BUILD ANN
# ---------------------------------------------------------------------------

def build_model(input_dim: int) -> keras.Model:
    """
    Build a deep ANN for 5-class CSAT classification.

    Parameters
    ----------
    input_dim : int  – number of input features

    Returns
    -------
    compiled keras.Model
    """
    inp = keras.Input(shape=(input_dim,), name="features")

    # ── Block 1 ─────────────────────────────────────────────────────────
    x = layers.BatchNormalization()(inp)
    x = layers.Dense(
        512,
        kernel_regularizer=regularizers.l2(1e-4),
        name="dense_1"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)

    # ── Block 2 ─────────────────────────────────────────────────────────
    x = layers.Dense(
        256,
        kernel_regularizer=regularizers.l2(1e-4),
        name="dense_2"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.30)(x)

    # ── Block 3 ─────────────────────────────────────────────────────────
    x = layers.Dense(
        128,
        kernel_regularizer=regularizers.l2(1e-4),
        name="dense_3"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.20)(x)

    # ── Block 4 ─────────────────────────────────────────────────────────
    x = layers.Dense(64, activation="relu", name="dense_4")(x)

    # ── Output ──────────────────────────────────────────────────────────
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inp, outputs=out, name="CSAT_ANN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LR_INITIAL),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()
    return model


# ---------------------------------------------------------------------------
# 4. CALLBACKS
# ---------------------------------------------------------------------------

def get_callbacks(model_path: str = MODEL_PATH) -> list:
    """Return training callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    checkpoint = callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    lr_reduce = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=LR_MIN,
        verbose=1,
    )

    return [early_stop, checkpoint, lr_reduce]


# ---------------------------------------------------------------------------
# 5. TRAIN
# ---------------------------------------------------------------------------

def train_model(
    X: np.ndarray,
    y: np.ndarray,
    model_path: str = MODEL_PATH,
    test_size: float = 0.20,
    val_size: float  = 0.10,
    split_idx: tuple = None,
) -> tuple:
    """
    Full training pipeline.

    Returns
    -------
    (model, history, X_test, y_test_int)
    """
    y_int, y_onehot = prepare_labels(y)
    class_weights   = None  # computed from the training split only (below)

    # ── Split ─────────────────────────────────────────────────────────────
    if split_idx is not None:
        tr_i, va_i, te_i = split_idx
        X_train, y_train = X[tr_i], y_onehot[tr_i]
        X_val,   y_val   = X[va_i], y_onehot[va_i]
        X_test,  y_test  = X[te_i], y_onehot[te_i]
    else:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_onehot, test_size=test_size, random_state=SEED, stratify=y_int
        )
        y_int_temp = y_temp.argmax(axis=1)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size / (1 - test_size),
            random_state=SEED, stratify=y_int_temp
        )
    class_weights = get_class_weights(y_train.argmax(axis=1))

    print(f"\n[MODEL] Train : {X_train.shape[0]:,}")
    print(f"[MODEL] Val   : {X_val.shape[0]:,}")
    print(f"[MODEL] Test  : {X_test.shape[0]:,}")

    model  = build_model(input_dim=X.shape[1])
    cbs    = get_callbacks(model_path)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=cbs,
        verbose=1,
    )

    y_test_int = y_test.argmax(axis=1)
    return model, history, X_test, y_test_int


# ---------------------------------------------------------------------------
# 6. EVALUATE
# ---------------------------------------------------------------------------

def evaluate_model(
    model: keras.Model,
    X_test: np.ndarray,
    y_test_int: np.ndarray,
    visuals_dir: str = "../visuals",
) -> dict:
    """
    Evaluate classification performance and plot:
      - Confusion matrix
      - Loss / accuracy curves

    Returns
    -------
    dict of metrics
    """
    os.makedirs(visuals_dir, exist_ok=True)

    y_pred_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred      = y_pred_prob.argmax(axis=1)

    acc    = accuracy_score(y_test_int, y_pred)
    f1_w   = f1_score(y_test_int, y_pred, average="weighted")
    f1_m   = f1_score(y_test_int, y_pred, average="macro")

    print(f"\n{'═'*55}")
    print(f"  TEST ACCURACY        : {acc:.4f}")
    print(f"  WEIGHTED F1-SCORE    : {f1_w:.4f}")
    print(f"  MACRO F1-SCORE       : {f1_m:.4f}")
    print(f"{'═'*55}\n")

    labels = [f"CSAT {i+1}" for i in range(NUM_CLASSES)]
    print(classification_report(y_test_int, y_pred, target_names=labels))

    # ── Confusion matrix ──────────────────────────────────────────────────
    cm = confusion_matrix(y_test_int, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Confusion Matrix – CSAT Classification", fontsize=14, pad=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(visuals_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"[PLOT] Confusion matrix saved.")

    return {"accuracy": acc, "f1_weighted": f1_w, "f1_macro": f1_m}


# ---------------------------------------------------------------------------
# 7. PLOT TRAINING HISTORY
# ---------------------------------------------------------------------------

def plot_training_history(
    history,
    visuals_dir: str = "../visuals",
) -> None:
    """Plot loss and accuracy curves over epochs."""
    os.makedirs(visuals_dir, exist_ok=True)
    hist = history.history

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(hist["loss"],     label="Train Loss",      linewidth=2)
    axes[0].plot(hist["val_loss"], label="Validation Loss",  linewidth=2, linestyle="--")
    axes[0].set_title("Training vs Validation Loss", fontsize=14)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(hist["accuracy"],     label="Train Acc",     linewidth=2)
    axes[1].plot(hist["val_accuracy"], label="Validation Acc", linewidth=2, linestyle="--")
    axes[1].set_title("Training vs Validation Accuracy", fontsize=14)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle("ANN Training History – CSAT Prediction", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(visuals_dir, "training_history.png"), dpi=150)
    plt.close()
    print("[PLOT] Training history saved.")


# ---------------------------------------------------------------------------
# 8. SAVE / LOAD
# ---------------------------------------------------------------------------

def save_model(model: keras.Model, path: str = MODEL_PATH) -> None:
    """Save model in Keras native format."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    print(f"[INFO] Model saved → {path}")


def load_saved_model(path: str = MODEL_PATH) -> keras.Model:
    """Load model from disk."""
    return keras.models.load_model(path)


# ---------------------------------------------------------------------------
# MAIN – standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Quick smoke-test with random data
    X_dummy = np.random.rand(1000, 320).astype(np.float32)
    y_dummy = np.random.randint(1, 6, size=1000)

    model, history, X_test, y_test_int = train_model(X_dummy, y_dummy)
    evaluate_model(model, X_test, y_test_int)
    plot_training_history(history)
