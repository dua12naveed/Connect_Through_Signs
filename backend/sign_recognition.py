
import sys
import time
import threading
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf


# --------------------------------------------------
# PROJECT PATHS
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


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FRAMES_PER_SEQUENCE = 30
FEATURES_PER_FRAME = 171
PREDICT_EVERY = 5
CONFIDENCE_THRESHOLD = 0.60


class SignRecognition:

    def __init__(self):

        print("Loading CTS Experiment C model...")

        self.model = tf.keras.models.load_model(
            str(MODEL_PATH)
        )

        self.class_names = np.load(
            str(CLASS_NAMES_PATH),
            allow_pickle=True
        ).tolist()

        print("CTS model loaded.")
        print("Classes:", self.class_names)

        # MediaPipe configuration
        BaseOptions = mp.tasks.BaseOptions
        RunningMode = mp.tasks.vision.RunningMode

        self.hand_detector = (
            mp.tasks.vision.HandLandmarker.create_from_options(
                mp.tasks.vision.HandLandmarkerOptions(
                    base_options=BaseOptions(
                        model_asset_path=str(HAND_MODEL)
                    ),
                    running_mode=RunningMode.VIDEO,
                    num_hands=2
                )
            )
        )

        self.face_detector = (
            mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(
                        model_asset_path=str(FACE_MODEL)
                    ),
                    running_mode=RunningMode.VIDEO,
                    num_faces=1,
                    output_face_blendshapes=True
                )
            )
        )

        self.pose_detector = (
            mp.tasks.vision.PoseLandmarker.create_from_options(
                mp.tasks.vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(
                        model_asset_path=str(POSE_MODEL)
                    ),
                    running_mode=RunningMode.VIDEO,
                    num_poses=1
                )
            )
        )

        self.frame_buffer = deque(
            maxlen=FRAMES_PER_SEQUENCE
        )

        self.probability_history = deque(maxlen=5)

        self.frame_count = 0
        self.previous_timestamp = -1

        self.last_prediction = "Collecting frames..."
        self.last_confidence = 0.0

        # Protect MediaPipe and prediction state
        self.lock = threading.Lock()

        print("MediaPipe detectors initialized.")

    def reset(self):

        with self.lock:

            self.frame_buffer.clear()
            self.probability_history.clear()

            self.frame_count = 0

            self.last_prediction = "Collecting frames..."
            self.last_confidence = 0.0

        return {
            "status": "reset",
            "message": "Recognition buffer reset."
        }

    def process_frame(self, image_bytes):

        with self.lock:

            # Decode browser JPEG frame
            image_array = np.frombuffer(
                image_bytes,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                raise ValueError("Invalid camera frame.")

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

            # Increasing timestamp for VIDEO mode
            timestamp_ms = int(time.monotonic() * 1000)

            if timestamp_ms <= self.previous_timestamp:
                timestamp_ms = self.previous_timestamp + 1

            self.previous_timestamp = timestamp_ms

            # Run all three detectors
            hand_results = self.hand_detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            face_results = self.face_detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            pose_results = self.pose_detector.detect_for_video(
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
                raise ValueError("Invalid feature values.")

            self.frame_buffer.append(keypoints)
            self.frame_count += 1

            hands_detected = len(hand_results.hand_landmarks)
            faces_detected = len(face_results.face_landmarks)
            pose_detected = bool(pose_results.pose_landmarks)

            # Run prediction
            if (
                len(self.frame_buffer) == FRAMES_PER_SEQUENCE
                and self.frame_count % PREDICT_EVERY == 0
            ):

                sequence = np.asarray(
                    self.frame_buffer,
                    dtype=np.float32
                )

                sequence = np.expand_dims(
                    sequence,
                    axis=0
                )

                probabilities = self.model(
                    sequence,
                    training=False
                ).numpy()[0]

                self.probability_history.append(
                    probabilities
                )

                average_probabilities = np.mean(
                    self.probability_history,
                    axis=0
                )

                predicted_index = int(
                    np.argmax(average_probabilities)
                )

                self.last_confidence = float(
                    average_probabilities[predicted_index]
                )

                if self.last_confidence >= CONFIDENCE_THRESHOLD:
                    self.last_prediction = (
                        self.class_names[predicted_index]
                    )
                else:
                    self.last_prediction = "Uncertain"

            # Return result to React
            return {
                "prediction": self.last_prediction,
                "confidence": round(self.last_confidence, 4),
                "hands_detected": hands_detected,
                "faces_detected": faces_detected,
                "pose_detected": pose_detected,
                "frames_collected": len(self.frame_buffer),
                "prediction_ready": (
                    len(self.frame_buffer) == FRAMES_PER_SEQUENCE
                )
            }

    def close(self):

        self.hand_detector.close()
        self.face_detector.close()
        self.pose_detector.close()

        print("MediaPipe detectors closed.")
