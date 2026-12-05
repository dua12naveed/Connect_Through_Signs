
import cv2
import mediapipe as mp

from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

VIDEO_PATH = (
    PROJECT_ROOT
    / "ml"
    / "external"
    / "wlasl"
    / "videos"
    / "no"
    / "38524.mp4"
)

HAND_MODEL = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "hand_landmarker.task"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "ml"
    / "external"
    / "wlasl"
    / "inspection"
)

TARGET_FRAMES = [31, 47]


# Hand landmark connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# --------------------------------------------------
# DRAW DETECTED HAND LANDMARKS
# --------------------------------------------------

def draw_hand_landmarks(frame, hand_landmarks):

    height, width, _ = frame.shape

    points = []

    for landmark in hand_landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Draw connections
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw individual landmarks
    for point in points:

        cv2.circle(
            frame,
            point,
            4,
            (0, 0, 255),
            -1
        )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(VIDEO_PATH)

    if not HAND_MODEL.exists():
        raise FileNotFoundError(HAND_MODEL)

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    BaseOptions = mp.tasks.BaseOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(HAND_MODEL)
        ),
        running_mode=RunningMode.IMAGE,
        num_hands=2
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("Could not open video.")
        return

    print("\nHAND DETECTION FRAME TEST")
    print("=" * 45)

    with mp.tasks.vision.HandLandmarker.create_from_options(
        options
    ) as detector:

        for target_frame in TARGET_FRAMES:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                target_frame
            )

            success, frame = cap.read()

            if not success:
                print(f"Could not read frame {target_frame}")
                continue

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            results = detector.detect(mp_image)

            hand_count = len(results.hand_landmarks)

            print(
                f"Frame {target_frame}: "
                f"{hand_count} hand(s) detected"
            )

            for hand_landmarks in results.hand_landmarks:
                draw_hand_landmarks(
                    frame,
                    hand_landmarks
                )

            cv2.putText(
                frame,
                f"Frame {target_frame} | Hands: {hand_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            output_path = (
                OUTPUT_FOLDER
                / f"38524_frame_{target_frame}_detected.jpg"
            )

            cv2.imwrite(
                str(output_path),
                frame
            )

            print("Saved:", output_path)

    cap.release()

    print("\nFRAME TEST COMPLETE")


if __name__ == "__main__":
    main()
