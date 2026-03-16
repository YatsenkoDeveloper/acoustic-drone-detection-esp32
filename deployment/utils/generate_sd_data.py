"""
Generate binary test file for ESP32 SD card validation.

Creates test_data.bin containing all validation set samples in INT8 format
for on-device testing. Also generates test_meta.csv with PC inference results
for verification.

Output format:
  Header (24 bytes):
    - uint32: total samples
    - uint32: sample size (bytes)
    - float32: input scale
    - int32: input zero point
    - float32: output scale
    - int32: output zero point
  
  For each sample:
    - int8: label (0 or 1)
    - int8[N]: quantized MFCC features
"""

import os
import struct
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Configuration
DATASET_PATH = "Binary_Drone_Audio"
TFLITE_MODEL = "model_int8.tflite"
SAMPLE_RATE = 16000
DURATION = 2
SAMPLES_PER_FILE = SAMPLE_RATE * DURATION
N_MFCC = 20
OUTPUT_BIN = "test_data.bin"
OUTPUT_META = "test_meta.csv"

def load_audio(path):
    """Load and pad/trim audio to fixed duration"""
    signal, _ = librosa.load(path, sr=SAMPLE_RATE)
    if len(signal) < SAMPLES_PER_FILE:
        signal = np.pad(signal, (0, SAMPLES_PER_FILE - len(signal)))
    else:
        signal = signal[:SAMPLES_PER_FILE]
    return signal

def extract_mfcc(signal):
    """Extract 20 MFCC coefficients"""
    return librosa.feature.mfcc(y=signal, sr=SAMPLE_RATE, n_mfcc=N_MFCC)

def normalize(features):
    """Per-sample normalization"""
    mean = np.mean(features)
    std = np.std(features) + 1e-6
    return (features - mean) / std

def float_to_int8(sample_float, scale, zero_point):
    """Quantize float32 to int8"""
    q = sample_float / scale + zero_point
    return np.clip(q, -128, 127).astype(np.int8)

# Load quantized model
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_scale = input_details[0]['quantization'][0]
input_zero_point = input_details[0]['quantization'][1]
output_scale = output_details[0]['quantization'][0]
output_zero_point = output_details[0]['quantization'][1]
input_shape = input_details[0]['shape']
sample_size = input_shape[1] * input_shape[2] * input_shape[3]

print(f"Sample size: {sample_size} bytes")
print(f"Input quantization: scale={input_scale}, zero_point={input_zero_point}")
print(f"Output quantization: scale={output_scale}, zero_point={output_zero_point}")

# Collect all dataset files
classes = sorted(os.listdir(DATASET_PATH))
all_paths, all_labels = [], []

for label_idx, class_name in enumerate(classes):
    class_path = os.path.join(DATASET_PATH, class_name)
    if not os.path.isdir(class_path):
        continue
    files = sorted([f for f in os.listdir(class_path) if f.endswith(".wav")])
    for fname in files:
        all_paths.append(os.path.join(class_path, fname))
        all_labels.append(label_idx)

all_labels = np.array(all_labels)

# Reproduce validation set split (same as training)
indices = np.arange(len(all_paths))
_, val_idx = train_test_split(
    indices, test_size=0.2, stratify=all_labels, random_state=42
)

val_paths = [all_paths[i] for i in val_idx]
val_labels = [all_labels[i] for i in val_idx]

print(f"\nValidation set: {len(val_paths)} files")
print(f"Class distribution: {np.bincount(np.array(val_labels))}")
print(f"Expected file size: {len(val_paths) * (1 + sample_size) / 1024 / 1024:.2f} MB")

# Write binary file with PC verification
correct = 0
total = len(val_paths)

with open(OUTPUT_BIN, 'wb') as bin_f, open(OUTPUT_META, 'w') as meta_f:
    # Write header
    bin_f.write(struct.pack('<I', total))
    bin_f.write(struct.pack('<I', sample_size))
    bin_f.write(struct.pack('<f', input_scale))
    bin_f.write(struct.pack('<i', input_zero_point))
    bin_f.write(struct.pack('<f', output_scale))
    bin_f.write(struct.pack('<i', output_zero_point))

    meta_f.write("index,filename,label,pc_prob,pc_pred,pc_correct\n")

    for i, (path, label) in enumerate(zip(val_paths, val_labels)):
        if i % 100 == 0:
            print(f"Processing {i}/{total}...")

        # Extract and quantize features
        signal = load_audio(path)
        features = extract_mfcc(signal)
        features = normalize(features)
        features = features[..., np.newaxis][np.newaxis, ...]

        # Pad to match model input shape
        target_t = input_shape[2]
        if features.shape[2] < target_t:
            features = np.pad(features, ((0,0),(0,0),(0,target_t-features.shape[2]),(0,0)))
        else:
            features = features[:, :, :target_t, :]

        sample_int8 = float_to_int8(features, input_scale, input_zero_point)

        # PC inference for verification
        interpreter.set_tensor(input_details[0]['index'], sample_int8)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        prob = (float(output[0][0]) - output_zero_point) * output_scale
        pred = 1 if prob > 0.5 else 0
        ok = (pred == label)
        
        if ok:
            correct += 1

        # Write to binary file
        bin_f.write(struct.pack('<b', label))
        bin_f.write(sample_int8.flatten().tobytes())

        # Write metadata
        fname = os.path.basename(path)
        class_name = classes[label]
        meta_f.write(f"{i},{class_name}/{fname},{label},{prob:.4f},{pred},{int(ok)}\n")

print(f"\n=== PC INT8 Validation Accuracy ===")
print(f"{correct}/{total} = {correct/total:.4f}")
print(f"\nSaved: {OUTPUT_BIN} ({os.path.getsize(OUTPUT_BIN)/1024/1024:.2f} MB)")
print(f"Metadata: {OUTPUT_META}")
print(f"\nCopy {OUTPUT_BIN} to SD card root directory")
