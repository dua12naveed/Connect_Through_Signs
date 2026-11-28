
import time
import cv2
import mediapipe as mp
from utils import extract_keypoints

# Path to the downloaded MediaPipe model
MODEL_PATH = "ml/models/hand_landmarker.task"

# Standard connections between the 21 hand landmarks
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_hand_landmarks(frame, hand_landmarks):
    height, width, _ = frame.shape

    # Convert normalized landmark coordinates into pixel coordinates
    points = [
        (int(lm.x * width), int(lm.y * height))
        for lm in hand_landmarks
    ]

    # Draw connections between landmarks
    for start, end in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw the 21 landmark points
    for x, y in points:
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


def main():

    # Configure MediaPipe Tasks API
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Starting hand landmark detection...")
    print("Press P to test keypoint extraction.")
    print("Press Q to quit.")

    try:
        with HandLandmarker.create_from_options(options) as landmarker:

            while True:
                success, frame = cap.read()

                if not success:
                    print("Error: Could not read camera frame.")
                    break

                # Mirror the camera view
                frame = cv2.flip(frame, 1)

                # Convert BGR image to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Create MediaPipe image
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # VIDEO mode requires increasing timestamps
                timestamp_ms = int(time.monotonic() * 1000)

                # Detect hands
                results = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                keypoints = extract_keypoints(results)

                # Draw detected hands
                hand_count = len(results.hand_landmarks)

                for hand_landmarks in results.hand_landmarks:
                    draw_hand_landmarks(frame, hand_landmarks)

                # Display detection status
                cv2.putText(
                    frame,
                    f"Hands detected: {hand_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.imshow("CTS - Live Hand Landmarks", frame)

                # Keyboard controls
                key = cv2.waitKey(1) & 0xFF

                if key == ord("p"):
                    print("\n--- Keypoint Extraction Test ---")
                    print("Hands detected:", len(results.hand_landmarks))
                    print("Vector shape:", keypoints.shape)
                    print("Total features:", keypoints.size)
                    print("Non-zero values:", sum(keypoints != 0))
                    print("First hand sample:", keypoints[:9])
                    print("Second hand sample:", keypoints[63:72])

                if key == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released. Detection stopped.")


if __name__ == "__main__":
    main()
