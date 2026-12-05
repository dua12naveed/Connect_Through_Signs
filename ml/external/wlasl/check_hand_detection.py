
import cv2
import mediapipe as mp
import numpy as np

import sys
from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Allow importing from the ml folder
sys.path.insert(0, str(PROJECT_ROOT / "ml"))

VIDEO_FOLDER = PROJECT_ROOT / "ml" / "external" / "wlasl" / "videos"
HAND_MODEL = PROJECT_ROOT / "ml" / "models" / "hand_landmarker.task"

FRAMES_PER_VIDEO = 30

SIGN_LABELS = {
    "no": "NO",
    "yes": "YES",
    "thank_you": "THANK YOU"
}

# Videos below this percentage will be flagged
LOW_DETECTION_THRESHOLD = 50.0


# --------------------------------------------------
# CHECK ONE VIDEO
# --------------------------------------------------

def check_video(video_path, hand_detector, timestamp_offset):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"  ERROR: Could not open {video_path.name}")
        return None, timestamp_offset

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if total_frames < 2 or fps <= 0:
        print(f"  ERROR: Invalid video {video_path.name}")
        cap.release()
        return None, timestamp_offset

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        FRAMES_PER_VIDEO,
        dtype=int
    )

    hands_detected = 0
    previous_timestamp = timestamp_offset - 1

    for frame_index in frame_indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()

        if not success:
            print(f"  ERROR: Frame read failed in {video_path.name}")
            cap.release()
            return None, timestamp_offset

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb_frame = np.ascontiguousarray(rgb_frame)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Keep timestamps increasing across all videos
        timestamp_ms = timestamp_offset + int(
            frame_index * 1000 / fps
        )

        if timestamp_ms <= previous_timestamp:
            timestamp_ms = previous_timestamp + 1

        previous_timestamp = timestamp_ms

        results = hand_detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if results.hand_landmarks:
            hands_detected += 1

    cap.release()

    # Move timestamp forward before processing the next video
    next_timestamp = timestamp_offset + int(
        total_frames * 1000 / fps
    ) + 1

    detection_percentage = (
        hands_detected / FRAMES_PER_VIDEO
    ) * 100

    return {
        "video": video_path.name,
        "detected": hands_detected,
        "total": FRAMES_PER_VIDEO,
        "percentage": detection_percentage
    }, next_timestamp


# --------------------------------------------------
# MAIN DIAGNOSTIC
# --------------------------------------------------

def main():

    if not HAND_MODEL.exists():
        raise FileNotFoundError(
            f"Hand model not found: {HAND_MODEL}"
        )

    if not VIDEO_FOLDER.exists():
        raise FileNotFoundError(
            f"Video folder not found: {VIDEO_FOLDER}"
        )

    BaseOptions = mp.tasks.BaseOptions
    RunningMode = mp.tasks.vision.RunningMode

    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(HAND_MODEL)
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=2
    )

    timestamp_offset = 0
    all_results = {}

    print("\nCTS HAND DETECTION DIAGNOSTIC")
    print("=" * 65)
    print(f"Frames sampled per video: {FRAMES_PER_VIDEO}")
    print(f"Low detection threshold: {LOW_DETECTION_THRESHOLD}%")

    with mp.tasks.vision.HandLandmarker.create_from_options(
        hand_options
    ) as hand_detector:

        for folder_name, label in SIGN_LABELS.items():

            sign_folder = VIDEO_FOLDER / folder_name

            if not sign_folder.exists():
                print(f"\nMissing folder: {sign_folder}")
                continue

            videos = sorted(sign_folder.glob("*.mp4"))

            print(f"\n--- {label} ({len(videos)} videos) ---")

            sign_results = []

            for video_path in videos:

                result, timestamp_offset = check_video(
                    video_path,
                    hand_detector,
                    timestamp_offset
                )

                if result is None:
                    continue

                sign_results.append(result)

                status = (
                    "LOW"
                    if result["percentage"] < LOW_DETECTION_THRESHOLD
                    else "OK"
                )

                print(
                    f"{result['video']}: "
                    f"{result['detected']}/{result['total']} frames "
                    f"({result['percentage']:.1f}%) - {status}"
                )

            all_results[label] = sign_results

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("HAND DETECTION SUMMARY")
    print("=" * 65)

    for label, results in all_results.items():

        if not results:
            print(f"{label}: No videos successfully checked")
            continue

        average_percentage = np.mean([
            item["percentage"] for item in results
        ])

        total_detected = sum(
            item["detected"] for item in results
        )

        total_sampled = sum(
            item["total"] for item in results
        )

        overall_percentage = (
            total_detected / total_sampled
        ) * 100

        low_videos = [
            item["video"]
            for item in results
            if item["percentage"] < LOW_DETECTION_THRESHOLD
        ]

        print(f"\n{label}")
        print(f"Videos checked: {len(results)}")
        print(f"Average per-video detection: {average_percentage:.1f}%")
        print(f"Overall frame detection: {overall_percentage:.1f}%")
        print(f"Low-detection videos: {len(low_videos)}")

        if low_videos:
            print("Flagged videos:", ", ".join(low_videos))

    print("\n" + "=" * 65)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
