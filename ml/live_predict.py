
import sys
import time
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf


# --------------------------------------------------
# PATHS AND MODEL
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
ML_DIR = ROOT_DIR / "ml"

sys.path.insert(0, str(ML_DIR))

from utils import extract_full_keypoints


MODEL_PATH = ROOT_DIR / "ml/models/combined_lstm_sign_classifier.keras"
CLASS_NAMES_PATH = ROOT_DIR / "ml/models/combined_lstm_class_names.npy"

HAND_MODEL = ROOT_DIR / "ml/models/hand_landmarker.task"
FACE_MODEL = ROOT_DIR / "ml/models/face_landmarker.task"
POSE_MODEL = ROOT_DIR / "ml/models/pose_landmarker.task"

FRAMES_PER_SEQUENCE = 30
FEATURES_PER_FRAME = 171
PREDICT_EVERY = 5
CONFIDENCE_THRESHOLD = 0.60


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

print("Loading CTS Experiment C model...")

model = tf.keras.models.load_model(str(MODEL_PATH))

class_names = np.load(
    str(CLASS_NAMES_PATH),
    allow_pickle=True
).tolist()

print("Model loaded.")
print("Classes:", class_names)
print("Input shape:", model.input_shape)


# --------------------------------------------------
# MEDIAPIPE CONFIGURATION
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode

hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(HAND_MODEL)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(FACE_MODEL)
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True
)

pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(POSE_MODEL)
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1
)


# --------------------------------------------------
# LIVE PREDICTION
# --------------------------------------------------

frame_buffer = deque(maxlen=FRAMES_PER_SEQUENCE)
probability_history = deque(maxlen=5)

frame_count = 0
last_prediction = "Collecting frames..."
last_confidence = 0.0

start_time = time.monotonic()
previous_timestamp = -1


def draw_text(frame, text, position, color=(255, 255, 255)):
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA
    )


print("\nStarting webcam...")
print("Show YES or THANK YOU clearly.")
print("Press R to reset the frame buffer.")
print("Press Q to quit.\n")


with (
    mp.tasks.vision.HandLandmarker.create_from_options(
        hand_options
    ) as hand_detector,

    mp.tasks.vision.FaceLandmarker.create_from_options(
        face_options
    ) as face_detector,

    mp.tasks.vision.PoseLandmarker.create_from_options(
        pose_options
    ) as pose_detector
):

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    try:
        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                print("Could not read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            rgb_frame = np.ascontiguousarray(rgb_frame)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Increasing timestamp for VIDEO mode
            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            if timestamp_ms <= previous_timestamp:
                timestamp_ms = previous_timestamp + 1

            previous_timestamp = timestamp_ms

            # Run all three landmark detectors
            hand_results = hand_detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            face_results = face_detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            pose_results = pose_detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # Extract the same 171 features used in training
            keypoints = extract_full_keypoints(
                hand_results,
                face_results,
                pose_results
            )

            if keypoints.shape != (FEATURES_PER_FRAME,):
                raise ValueError(
                    f"Unexpected feature shape: {keypoints.shape}"
                )

            if not np.all(np.isfinite(keypoints)):
                raise ValueError("Non-finite feature values detected.")

            frame_buffer.append(keypoints)
            frame_count += 1

            # --------------------------------------------------
            # MODEL PREDICTION
            # --------------------------------------------------

            if (
                len(frame_buffer) == FRAMES_PER_SEQUENCE
                and frame_count % PREDICT_EVERY == 0
            ):

                sequence = np.asarray(
                    frame_buffer,
                    dtype=np.float32
                )

                sequence = np.expand_dims(sequence, axis=0)

                probabilities = model.predict(
                    sequence,
                    verbose=0
                )[0]

                probability_history.append(probabilities)

                # Smooth predictions across recent windows
                average_probabilities = np.mean(
                    probability_history,
                    axis=0
                )

                predicted_index = int(
                    np.argmax(average_probabilities)
                )

                last_confidence = float(
                    average_probabilities[predicted_index]
                )

                if last_confidence >= CONFIDENCE_THRESHOLD:
                    last_prediction = class_names[predicted_index]
                else:
                    last_prediction = "Uncertain"

            # --------------------------------------------------
            # DISPLAY INFORMATION
            # --------------------------------------------------

            hands_detected = len(hand_results.hand_landmarks)

            faces_detected = len(face_results.face_landmarks)

            pose_detected = bool(pose_results.pose_landmarks)

            cv2.rectangle(
                frame,
                (0, 0),
                (frame.shape[1], 175),
                (25, 25, 25),
                -1
            )

            draw_text(
                frame,
                "CONNECT THROUGH SIGNS - LIVE TEST",
                (20, 30),
                (0, 220, 255)
            )

            if len(frame_buffer) < FRAMES_PER_SEQUENCE:
                status = (
                    f"Collecting frames: "
                    f"{len(frame_buffer)}/{FRAMES_PER_SEQUENCE}"
                )
            else:
                status = "Prediction active"

            draw_text(
                frame,
                status,
                (20, 65)
            )

            draw_text(
                frame,
                f"Prediction: {last_prediction}",
                (20, 105),
                (0, 255, 0)
            )

            draw_text(
                frame,
                f"Confidence: {last_confidence * 100:.1f}%",
                (20, 145)
            )

            draw_text(
                frame,
                f"Hands: {hands_detected} | Face: {faces_detected} | "
                f"Upper body: {'Yes' if pose_detected else 'No'}",
                (20, frame.shape[0] - 20),
                (255, 255, 0)
            )

            cv2.imshow(
                "CTS - Live Sign Recognition",
                frame
            )

            # --------------------------------------------------
            # KEYBOARD CONTROLS
            # --------------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                frame_buffer.clear()
                probability_history.clear()

                frame_count = 0
                last_prediction = "Collecting frames..."
                last_confidence = 0.0

                print("Prediction buffer reset.")

    finally:
        cap.release()
        cv2.destroyAllWindows()


print("CTS live prediction stopped.")
