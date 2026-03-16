"""
Quick float32/INT8 validation script.
Trains CNN-MFCC20 model and reports quantization impact.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import librosa
import tensorflow as tf
import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

# Configuration
DATASET_PATH = "Binary_Drone_Audio"
SAMPLE_RATE = 16000
DURATION = 2
SAMPLES_PER_FILE = SAMPLE_RATE * DURATION

EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

def load_audio_file(path):
    """Load and pad/trim audio to fixed duration"""
    signal, _ = librosa.load(path, sr=SAMPLE_RATE)
    if len(signal) < SAMPLES_PER_FILE:
        signal = np.pad(signal, (0, SAMPLES_PER_FILE - len(signal)))
    else:
        signal = signal[:SAMPLES_PER_FILE]
    return signal

def extract_features(signal):
    """Extract 20 MFCC coefficients"""
    return librosa.feature.mfcc(y=signal, sr=SAMPLE_RATE, n_mfcc=20)

def load_dataset():
    """Load dataset with MFCC-20 features"""
    X, y = [], []
    classes = sorted(os.listdir(DATASET_PATH))

    for label, class_name in enumerate(classes):
        class_path = os.path.join(DATASET_PATH, class_name)
        if not os.path.isdir(class_path):
            continue
        for file in os.listdir(class_path):
            if file.endswith(".wav"):
                signal = load_audio_file(os.path.join(class_path, file))
                features = extract_features(signal)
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

def convert_to_int8(model, X_train):
    """Convert model to INT8 TFLite"""
    def representative_data_gen():
        for i in range(200):
            yield [X_train[i:i+1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    return converter.convert()

def evaluate_tflite(tflite_model, X_val, y_val):
    """Evaluate INT8 TFLite model"""
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_scale, input_zero_point = input_details[0]['quantization']
    output_scale, output_zero_point = output_details[0]['quantization']

    preds = []
    start_time = time.time()

    for i in range(len(X_val)):
        sample = X_val[i:i+1]
        sample_int8 = sample / input_scale + input_zero_point
        sample_int8 = np.clip(sample_int8, -128, 127).astype(np.int8)

        interpreter.set_tensor(input_details[0]['index'], sample_int8)
        interpreter.invoke()

        output = interpreter.get_tensor(output_details[0]['index'])
        output = (output.astype(np.float32) - output_zero_point) * output_scale
        preds.append(output[0][0])

    total_time = time.time() - start_time
    avg_latency_ms = (total_time / len(X_val)) * 1000

    preds_binary = (np.array(preds) > 0.5).astype(int)
    acc = accuracy_score(y_val, preds_binary)
    f1 = f1_score(y_val, preds_binary)
    auc = roc_auc_score(y_val, preds)

    return acc, f1, auc, avg_latency_ms

# Main pipeline
X, y = load_dataset()
print(f"Class distribution: {np.bincount(y)}")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(weights))

model = build_cnn(X.shape[1:])
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    verbose=0
)

# Evaluate float32
y_pred = model.predict(X_val, verbose=0).flatten()
y_bin = (y_pred > 0.5).astype(int)

float_acc = accuracy_score(y_val, y_bin)
float_f1 = f1_score(y_val, y_bin)
float_auc = roc_auc_score(y_val, y_pred)

print("\n=== FLOAT32 RESULTS ===")
print(f"Accuracy: {float_acc:.4f}")
print(f"F1:       {float_f1:.4f}")
print(f"ROC-AUC:  {float_auc:.4f}")

# Convert and save
tflite_model = convert_to_int8(model, X_train)
with open("model_int8.tflite", "wb") as f:
    f.write(tflite_model)
size_kb = len(tflite_model) / 1024

# Evaluate INT8
int8_acc, int8_f1, int8_auc, latency = evaluate_tflite(tflite_model, X_val, y_val)

print("\n=== INT8 RESULTS ===")
print(f"Accuracy: {int8_acc:.4f}")
print(f"F1:       {int8_f1:.4f}")
print(f"ROC-AUC:  {int8_auc:.4f}")
print(f"Model size: {size_kb:.1f} KB")
print(f"Avg inference: {latency:.2f} ms/sample")

print("\n=== QUANTIZATION IMPACT ===")
print(f"Accuracy: {float_acc - int8_acc:+.4f}")
print(f"F1:       {float_f1 - int8_f1:+.4f}")
print(f"AUC:      {float_auc - int8_auc:+.4f}")
