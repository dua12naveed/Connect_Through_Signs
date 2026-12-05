
import inspect
from dataclasses import fields
from mediapipe.tasks.python.vision import HolisticLandmarkerResult

print("=" * 55)
print("HOLISTIC LANDMARK RESULT STRUCTURE")
print("=" * 55)

print("\nAvailable result fields:")

for field in fields(HolisticLandmarkerResult):
    print("-", field.name)

print("\nResult annotations:")
print(HolisticLandmarkerResult.__annotations__)

print("\nResult constructor:")
print(inspect.signature(HolisticLandmarkerResult))

print("\nInspection completed.")
