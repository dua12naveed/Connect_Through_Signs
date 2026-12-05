
import cv2
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent
SEGMENTS_DIR = BASE_DIR / "segments"

extensions = {".mp4", ".webm", ".mkv"}

files = [
    p for p in SEGMENTS_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

results = []
failed = []

for path in files:

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        failed.append((str(path), "Cannot open"))
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    duration = frame_count / fps if fps > 0 else 0

    if frame_count <= 0 or fps <= 0:
        failed.append((str(path), "Invalid frames or FPS"))
    else:
        results.append({
            "path": path,
            "split": path.parent.parent.name,
            "sign": path.parent.name,
            "frames": int(frame_count),
            "fps": fps,
            "duration": duration,
        })

    cap.release()


print("=" * 60)
print("CROPPED VIDEO QUALITY CHECK")
print("=" * 60)

print("Video files found:", len(files))
print("Readable videos:", len(results))
print("Failed videos:", len(failed))

if results:
    print("\nVIDEOS BY SPLIT AND SIGN:")
    counts = Counter(
        (r["split"], r["sign"]) for r in results
    )

    for key, count in sorted(counts.items()):
        print(f"{key[0]:5} | {key[1]:10} | {count}")

    durations = [r["duration"] for r in results]
    print("\nDURATION STATISTICS:")
    print(f"Shortest: {min(durations):.2f} seconds")
    print(f"Longest:  {max(durations):.2f} seconds")
    print(f"Average:  {sum(durations)/len(durations):.2f} seconds")

if failed:
    print("\nFAILED FILES:")
    for item in failed:
        print(item)

print("\nQuality check completed.")
