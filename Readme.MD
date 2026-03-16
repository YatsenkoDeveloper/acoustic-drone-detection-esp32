# Acoustic Drone Detection on ESP32

Real-time acoustic drone classification using convolutional neural networks on ESP32-CAM microcontroller. Achieves 97.57% accuracy with 180ms inference latency on commodity hardware.

## Dataset

This work uses the Binary Drone Audio Dataset by Al-Emadi et al.:
https://github.com/saraalemadi/DroneAudioDataset

- 11,704 audio samples (16 kHz, 2 seconds each)
- 1,332 drone samples (Parrot Bebop, Parrot Mambo)
- 10,372 non-drone samples (ESC-50 environmental sounds)
- 8:1 class imbalance

## Repository Structure

```
acoustic-drone-detection-esp32/
├── training/              Model training scripts
│   ├── experiment.py      Complete pipeline (9 model variants)
│   └── inference.py       Quick CNN-MFCC20 validation
├── quantization/          TFLite conversion
│   └── convert_to_cpp.py  Generate C array for firmware
├── deployment/            ESP32 firmware
│   ├── esp32/             ESP-IDF project
│   └── utils/             Helper scripts
├── models/                Trained models
│   └── cnn_mfcc20_int8.tflite
└── results/               Paper figures
    ├── Figure_1.png
    └── Figure_2.png
```

## Results

Best model: CNN with MFCC-20 features, INT8 quantization
- Validation accuracy: 97.57% (2,341 samples)
- Inference time: 180 ms per 2-second segment
- Model size: 96 KB
- Hardware: ESP32-CAM (160 MHz, 4MB PSRAM)

Performance comparison on MFCC-20 features:

| Architecture | Accuracy | F1-Score | Size (KB) |
|--------------|----------|----------|-----------|
| CNN          | 97.57%   | 89.98%   | 96        |
| DS-CNN       | 95.51%   | 83.21%   | 114       |
| MobileNet-v2 | 88.65%   | 0.00%    | 411       |

MobileNet-v2 (alpha=0.25) failed catastrophically on the imbalanced dataset, predicting only the majority class despite 88.65% nominal accuracy.

## Quick Start

### Training

```bash
pip install -r requirements.txt
cd training
python experiment.py
```

Trains 9 model variants (3 architectures x 3 feature types) and generates evaluation plots.

### Quantization

```bash
cd quantization
python convert_to_cpp.py
```

Converts TFLite model to C array for embedding in firmware.

### ESP32 Deployment

Requirements:
- ESP32-CAM development board
- ESP-IDF v5.0+
- 8GB microSD card (FAT32)

Build and flash:
```bash
cd deployment/esp32
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```

### Hardware Validation

Generate test data for SD card:
```bash
python deployment/utils/generate_sd_data.py
```

Copy test_data.bin to SD card root directory, insert into ESP32-CAM, and run firmware to verify on-device accuracy.

## Key Findings

1. MobileNet failure mode: Collapsed to exclusive majority-class prediction on 8:1 imbalanced data, achieving 0.0 F1-score.

2. Quantization improvement: INT8 post-training quantization improved accuracy from 97.48% (float32) to 97.57% (int8), contrary to typical degradation.

3. Hardware validation: Complete validation on 2,341 samples directly on ESP32 hardware, not simulation.

## License

MIT License - see LICENSE file.

## Acknowledgments

Dataset: Binary Drone Audio Dataset by Al-Emadi et al. (https://github.com/saraalemadi/DroneAudioDataset)

Framework: TensorFlow Lite for Microcontrollers

Platform: Espressif ESP-IDF v5.5