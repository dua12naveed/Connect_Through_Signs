
import cv2
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MANIFEST = BASE_DIR / "segments_manifest.csv"

df = pd.read_csv(MANIFEST)

video_info = {}
invalid = []

for _, row in df.iterrows():

    video_id = row["video_id"]
    video_path = row["video_path"]

    if video_id not in video_info:

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            video_info[video_id] = None
        else:
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = cap.get(cv2.CAP_PROP_FPS)

            duration = (
                frame_count / fps
                if fps and fps > 0 else 0
            )

            video_info[video_id] = duration

        cap.release()

    duration = video_info[video_id]

    if duration is None:
        invalid.append((video_id, "Cannot open video"))
        continue

    if row["start_time"] < 0:
        invalid.append((video_id, "Negative start time"))

    elif row["end_time"] > duration + 0.5:
        invalid.append((
            video_id,
            f"End time {row['end_time']:.3f}s exceeds "
            f"video duration {duration:.3f}s"
        ))


print("=" * 60)
print("MS-ASL VIDEO TIMESTAMP VALIDATION")
print("=" * 60)

print("Segments checked:", len(df))
print("Unique source videos:", len(video_info))
print("Videos opened:", sum(
    value is not None for value in video_info.values()
))
print("Invalid segments:", len(invalid))

if invalid:
    print("\nINVALID ENTRIES:")
    for item in invalid:
        print(item)
else:
    print("\nAll annotation timestamps fit within their videos.")

print("\nSplit counts:")
print(df.groupby(["split", "sign"]).size().to_string())
