
import json
import tensorflow as tf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.tflite"
LABEL_PATH = BASE_DIR / "sign_to_prediction_index_map.json"

print("=" * 50)
print("GOOGLE ASL MODEL INSPECTION")
print("=" * 50)

# Check files
print("\nChecking files...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model missing: {MODEL_PATH}")

if not LABEL_PATH.exists():
    raise FileNotFoundError(f"Labels missing: {LABEL_PATH}")

print("Model size:", round(MODEL_PATH.stat().st_size / 1024 / 1024, 2), "MB")

# Load labels
with open(LABEL_PATH, "r", encoding="utf-8") as file:
    labels = json.load(file)

print("\nTotal sign classes:", len(labels))
print("YES index:", labels.get("yes"))
print("THANK YOU index:", labels.get("thankyou"))

# Load TensorFlow Lite model
print("\nLoading TensorFlow Lite model...")

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH)
)

interpreter.allocate_tensors()

# Inspect inputs
print("\nMODEL INPUTS")

for item in interpreter.get_input_details():
    print("Name:", item["name"])
    print("Shape:", item["shape"])
    print("Shape signature:", item["shape_signature"])
    print("Data type:", item["dtype"])

# Inspect outputs
print("\nMODEL OUTPUTS")

for item in interpreter.get_output_details():
    print("Name:", item["name"])
    print("Shape:", item["shape"])
    print("Data type:", item["dtype"])

# Inspect signatures
print("\nMODEL SIGNATURES")
print(interpreter.get_signature_list())

print("\nInspection completed successfully.")

