"""
Convert TFLite model to C array for embedding in ESP32 firmware.
Generates model_data.cc file that can be compiled into the binary.
"""

INPUT_FILE = "model_int8.tflite"
OUTPUT_FILE = "model_data.cc"

with open(INPUT_FILE, "rb") as f:
    data = f.read()

with open(OUTPUT_FILE, "w") as f:
    f.write("// Auto-generated from model_int8.tflite\n")
    f.write("// Do not edit manually\n\n")
    f.write("const unsigned char model_int8_tflite[] = {\n")
    
    for i, byte in enumerate(data):
        if i % 12 == 0:
            f.write("\n  ")
        f.write(f"0x{byte:02x}, ")
    
    f.write("\n};\n\n")
    f.write(f"const unsigned int model_int8_tflite_len = {len(data)};\n")

print(f"Generated {OUTPUT_FILE}")
print(f"Model size: {len(data) / 1024:.1f} KB")
