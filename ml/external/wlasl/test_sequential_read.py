
import cv2
from pathlib import Path

VIDEO_FOLDER = Path("ml/external/wlasl/videos")

FILES = [
    "no/38532.mp4",
    "no/38533.mp4",
    "yes/64283.mp4",
    "yes/64291.mp4",
    "yes/64292.mp4",
    "yes/64293.mp4",
    "thank_you/57659.mp4"
]

print("\nSEQUENTIAL VIDEO READING TEST")
print("=" * 60)

for file in FILES:

    video_path = VIDEO_FOLDER / file
    cap = cv2.VideoCapture(str(video_path))

    reported_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    decoded_frames = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        decoded_frames += 1

    cap.release()

    print(f"\nVideo: {video_path.name}")
    print(f"Reported frames: {reported_frames}")
    print(f"Successfully decoded: {decoded_frames}")

    if decoded_frames == reported_frames:
        print("Status: All reported frames decoded")
    else:
        print("Status: Frame count mismatch")

print("\nTEST COMPLETE")

