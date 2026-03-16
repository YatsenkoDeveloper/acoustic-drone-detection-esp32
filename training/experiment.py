"""
Complete training pipeline for acoustic drone detection.
Trains 9 model variants (3 architectures × 3 feature types) and generates
all evaluation plots and confusion matrices.

Dataset: Binary Drone Audio (11,704 samples)
Split: 80/20 train/val with random_state=42 for reproducibility
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight

# Configuration
DATASET_PATH = "Binary_Drone_Audio"
SAMPLE_RATE = 16000
DURATION = 2
SAMPLES_PER_FILE = SAMPLE_RATE * DURATION

EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

FEATURE_TYPES = ["mfcc13", "mfcc20", "mel"]
ARCHITECTURES = ["cnn", "dscnn", "mobilenet"]

def load_audio_file(file_path):
    """Load and pad/trim audio to fixed duration"""
    signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    if len(signal) < SAMPLES_PER_FILE:
        padding = SAMPLES_PER_FILE - len(signal)
        signal = np.pad(signal, (0, padding))
    else:
        signal = signal[:SAMPLES_PER_FILE]
    return signal

def extract_features(signal, feature_type):
    """Extract audio features: MFCC-13, MFCC-20, or Mel-spectrogram"""
    if feature_type == "mfcc13":
        features = librosa.feature.mfcc(y=signal, sr=SAMPLE_RATE, n_mfcc=13)
    elif feature_type == "mfcc20":
        features = librosa.feature.mfcc(y=signal, sr=SAMPLE_RATE, n_mfcc=20)
    elif feature_type == "mel":
        features = librosa.feature.melspectrogram(y=signal, sr=SAMPLE_RATE, n_mels=64)
        features = librosa.power_to_db(features, ref=np.max)
    else:
        raise ValueError("Unknown feature type")
    return features

def load_dataset(feature_type):
    """Load complete dataset with specified features"""
    X = []
    y = []
    class_names = sorted(os.listdir(DATASET_PATH))

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(DATASET_PATH, class_name)
        if not os.path.isdir(class_path):
            continue
        for file in os.listdir(class_path):
            if file.endswith(".wav"):
                file_path = os.path.join(class_path, file)
                signal = load_audio_file(file_path)
                features = extract_features(signal, feature_type)
                X.append(features)
                y.append(label)

    X = np.array(X)
    y = np.array(y)

    # Per-sample normalization
    mean = np.mean(X, axis=(1,2), keepdims=True)
    std = np.std(X, axis=(1,2), keepdims=True) + 1e-6
    X = (X - mean) / std

    X = X[..., np.newaxis]
    return X, y

def build_cnn(input_shape):
    """Standard CNN architecture"""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(16, (3,3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Conv2D(32, (3,3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    return model

def build_dscnn(input_shape):
    """Depthwise-Separable CNN architecture"""
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.SeparableConv2D(16, (3,3), activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling2D((2,2))(x)
    x = tf.keras.layers.SeparableConv2D(32, (3,3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2,2))(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs)

def build_mobilenet(input_shape):
    """MobileNet-v2 (alpha=0.25) architecture"""
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Resizing(32, 32)(inputs)
    x = tf.keras.layers.Conv2D(3, (1,1), padding="same")(x)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(32,32,3),
        include_top=False,
        weights=None,
        alpha=0.25
    )
    x = base(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs)

def get_model(name, input_shape):
    """Factory function for model creation"""
    if name == "cnn":
        return build_cnn(input_shape)
    elif name == "dscnn":
        return build_dscnn(input_shape)
    elif name == "mobilenet":
        return build_mobilenet(input_shape)

def train_and_evaluate(model, X_train, y_train, X_val, y_val, class_weights):
    """Train model and return metrics"""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        verbose=0,
        callbacks=[early_stop]
    )

    y_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int)

    acc = np.mean(y_pred.flatten() == y_val)
    f1 = f1_score(y_val, y_pred)

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))
    print("Classification Report:")
    print(classification_report(y_val, y_pred))

    return acc, f1, history, y_pred

def convert_to_tflite(model, X_train):
    """Convert model to INT8 TFLite format"""
    def representative_data_gen():
        for i in range(min(200, len(X_train))):
            yield [X_train[i:i+1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    return tflite_model

# Main experiment loop
results = []

for feature_type in FEATURE_TYPES:
    print(f"\n{'='*50}")
    print(f"FEATURE: {feature_type}")
    print('='*50)
    
    X, y = load_dataset(feature_type)
    print(f"Class distribution: {np.bincount(y)}")

    # Stratified train/val split with fixed random seed
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # Compute class weights to handle imbalance
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights = dict(enumerate(weights))

    for arch in ARCHITECTURES:
        print(f"\n--- Architecture: {arch} ---")
        model = get_model(arch, X.shape[1:])

        acc, f1, history, y_pred = train_and_evaluate(
            model, X_train, y_train, X_val, y_val, class_weights
        )

        # Save training accuracy curve
        plt.figure()
        plt.plot(history.history["accuracy"], label="Train")
        plt.plot(history.history["val_accuracy"], label="Validation")
        plt.title(f"Training Accuracy - {feature_type} - {arch}")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.ylim(0, 1)
        plt.savefig(f"accuracy_{feature_type}_{arch}.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Save training loss curve
        plt.figure()
        plt.plot(history.history["loss"], label="Train")
        plt.plot(history.history["val_loss"], label="Validation")
        plt.title(f"Training Loss - {feature_type} - {arch}")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.savefig(f"loss_{feature_type}_{arch}.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Save confusion matrix
        cm = confusion_matrix(y_val, y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["No Drone", "Drone"]
        )
        fig, ax = plt.subplots()
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Confusion Matrix - {feature_type} - {arch}")
        plt.savefig(f"confusion_{feature_type}_{arch}.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Convert to TFLite and record results
        tflite_model = convert_to_tflite(model, X_train)
        size_kb = len(tflite_model) / 1024

        results.append({
            "feature":       feature_type,
            "architecture":  arch,
            "accuracy":      acc,
            "f1_score":      f1,
            "model_size_kb": size_kb
        })

# Print final results table
print("\n" + "="*50)
print("FINAL RESULTS")
print("="*50)
for r in results:
    print(f"{r['feature']:8s} {r['architecture']:10s} "
          f"Acc: {r['accuracy']:.4f} F1: {r['f1_score']:.4f} "
          f"Size: {r['model_size_kb']:.1f} KB")

# Generate comparison charts
for feature in FEATURE_TYPES:
    subset = [r for r in results if r["feature"] == feature]
    names  = [r["architecture"] for r in subset]
    accs   = [r["accuracy"]     for r in subset]
    f1s    = [r["f1_score"]     for r in subset]
    sizes  = [r["model_size_kb"] for r in subset]

    x = np.arange(len(names))
    width = 0.35

    # Accuracy + F1 comparison
    fig, ax = plt.subplots()
    ax.bar(x - width/2, accs, width, label="Accuracy")
    ax.bar(x + width/2, f1s,  width, label="F1 Score")
    ax.set_title(f"Performance Comparison - {feature}")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.legend()
    plt.savefig(f"comparison_accuracy_{feature}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Model size comparison
    fig, ax = plt.subplots()
    ax.bar(names, sizes, color="steelblue")
    ax.set_title(f"Model Size - {feature}")
    ax.set_ylabel("KB")
    plt.savefig(f"comparison_size_{feature}.png", dpi=300, bbox_inches="tight")
    plt.close()

# Overall comparison across all variants
labels = [f"{r['feature']}\n{r['architecture']}" for r in results]
accs   = [r["accuracy"] for r in results]
f1s    = [r["f1_score"] for r in results]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - width/2, accs, width, label="Accuracy")
ax.bar(x + width/2, f1s,  width, label="F1 Score")
ax.set_title("All Architectures & Features Comparison")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8, rotation=45, ha="right")
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig("comparison_all.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nGenerated 34 plots:")
print("  - 9 accuracy curves")
print("  - 9 loss curves")
print("  - 9 confusion matrices")
print("  - 3 feature comparisons (accuracy)")
print("  - 3 feature comparisons (size)")
print("  - 1 overall comparison")
