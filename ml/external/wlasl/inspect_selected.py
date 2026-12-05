
import json

metadata_path = "ml/external/wlasl/samples.json"

with open(metadata_path, "r", encoding="utf-8") as file:
    data = json.load(file)

records = next(iter(data.values()))

targets = {"YES", "NO", "THANK YOU"}

selected = [
    record for record in records
    if record.get("gloss", {}).get("label", "").strip().upper() in targets
]

print("\nSELECTED ASL VIDEOS")
print("=" * 85)

total_size = 0

for record in selected:
    label = record["gloss"]["label"]
    filepath = record["filepath"]
    size = record.get("metadata", {}).get("size_bytes", 0)

    total_size += size

    print(f"\nSign: {label}")
    print(f"Video: {filepath}")
    print(f"Size: {size:,} bytes")

print("\n" + "=" * 85)
print("TOTAL SELECTED VIDEOS:", len(selected))
print("TOTAL VIDEO SIZE:", f"{total_size:,} bytes")
print("TOTAL SIZE IN MB:", round(total_size / (1024 * 1024), 2))
