
import cv2
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MANIFEST = BASE_DIR / "segments_manifest.csv"
OUTPUT_DIR = BASE_DIR / "segments"

df = pd.read_csv(MANIFEST)

success = 0
failed = []

print("=" * 60)
print("MS-ASL SEGMENT CROPPING")
print("=" * 60)

for _, row in df.iterrows():

    split = row["split"]
    sign = row["sign"].replace(" ", "_")
    video_id = row["video_id"]

    start = float(row["start_time"])
    end = float(row["end_time"])

    source = Path(row["video_path"])

    destination_folder = OUTPUT_DIR / split / sign
    destination_folder.mkdir(parents=True, exist_ok=True)

    destination = (
        destination_folder /
        f"{row['segment_id']}_{video_id}.mp4"
    )

    if destination.exists() and destination.stat().st_size > 0:
        success += 1
        continue

    cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        failed.append((video_id, "Cannot open source"))
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        failed.append((video_id, "Invalid video properties"))
        continue

    start_frame = max(0, int(start * fps))
    end_frame = int(end * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    frames_written = 0

    while cap.get(cv2.CAP_PROP_POS_FRAMES) < end_frame:

        ret, frame = cap.read()

        if not ret:
            break

        writer.write(frame)
        frames_written += 1

    cap.release()
    writer.release()

    if frames_written > 0 and destination.exists():
        success += 1
    else:
        failed.append((video_id, "No frames written"))
        if destination.exists():
            destination.unlink()

print("\nCROPPING SUMMARY")
print("Expected segments:", len(df))
print("Successful segments:", success)
print("Failed segments:", len(failed))

if failed:
    print("\nFAILED EXAMPLES:")
    for item in failed[:15]:
        print(item)

print("\nOutput directory:", OUTPUT_DIR)
