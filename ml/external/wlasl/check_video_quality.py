
import cv2
from pathlib import Path

VIDEO_FOLDER = Path("ml/external/wlasl/videos")

for sign_folder in sorted(VIDEO_FOLDER.iterdir()):
    if not sign_folder.is_dir():
        continue

    print(f"\n--- {sign_folder.name.upper()} ---")

    for video_path in sorted(sign_folder.glob("*.mp4")):
        cap = cv2.VideoCapture(str(video_path))

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        duration = frames / fps if fps > 0 else 0

        print(
            f"{video_path.name}: "
            f"{width}x{height}, "
            f"{duration:.2f}s, "
            f"{fps:.1f} FPS"
        )

        cap.release()
