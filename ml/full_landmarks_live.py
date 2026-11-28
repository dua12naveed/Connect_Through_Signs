
import time
import cv2
import numpy as np
import mediapipe as mp

from utils import extract_full_keypoints


# --------------------------------------------------
# MODEL PATHS
# --------------------------------------------------

HAND_MODEL = "ml/models/hand_landmarker.task"
FACE_MODEL = "ml/models/face_landmarker.task"
POSE_MODEL = "ml/models/pose_landmarker.task"


# --------------------------------------------------
# MEDIAPIPE TASKS API
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# Hand detector
hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)


# Face detector
face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=FACE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True
)


# Pose detector
pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1
)


# --------------------------------------------------
# UPPER BODY LANDMARK INDICES
# --------------------------------------------------

UPPER_BODY_INDICES = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16
}


# --------------------------------------------------
# CREATE DETECTORS
# --------------------------------------------------

with (
    mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as hand_detector,
    mp.tasks.vision.FaceLandmarker.create_from_options(face_options) as face_detector,
    mp.tasks.vision.PoseLandmarker.create_from_options(pose_options) as pose_detector
):

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Full landmark detection started.")
    print("Detecting hands, face and upper body.")
    print("Press P to test feature extraction.")
    print("Press Q to quit.")

    start_time = time.monotonic()
    previous_timestamp = -1

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Generate increasing timestamps
        timestamp_ms = int(
            (time.monotonic() - start_time) * 1000
        )

        if timestamp_ms <= previous_timestamp:
            timestamp_ms = previous_timestamp + 1

        previous_timestamp = timestamp_ms

        # --------------------------------------------------
        # RUN ALL THREE DETECTORS
        # --------------------------------------------------

        hand_results = hand_detector.detect_for_video(
            mp_image, timestamp_ms
        )

        face_results = face_detector.detect_for_video(
            mp_image, timestamp_ms
        )

        pose_results = pose_detector.detect_for_video(
            mp_image, timestamp_ms
        )


        # --------------------------------------------------
        # COMBINED FEATURE EXTRACTION
        # --------------------------------------------------

        full_keypoints = extract_full_keypoints(
            hand_results,
            face_results,
            pose_results
        )


        # --------------------------------------------------
        # HAND LANDMARKS
        # --------------------------------------------------

        hands_detected = len(hand_results.hand_landmarks)

        for hand_landmarks in hand_results.hand_landmarks:

            for landmark in hand_landmarks:

                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    3,
                    (0, 255, 0),
                    -1
                )


        # --------------------------------------------------
        # FACE LANDMARKS
        # --------------------------------------------------

        faces_detected = len(face_results.face_landmarks)

        for face_landmarks in face_results.face_landmarks:

            selected_face_indices = [
                1, 10, 13, 14, 33, 61, 152, 263, 291
            ]

            for index in selected_face_indices:

                landmark = face_landmarks[index]

                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    2,
                    (255, 0, 255),
                    -1
                )


        # --------------------------------------------------
        # UPPER BODY LANDMARKS
        # --------------------------------------------------

        upper_body_detected = False

        if pose_results.pose_landmarks:

            upper_body_detected = True

            pose_landmarks = pose_results.pose_landmarks[0]

            for name, index in UPPER_BODY_INDICES.items():

                landmark = pose_landmarks[index]

                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    6,
                    (255, 0, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    name,
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 0, 0),
                    1
                )


        # --------------------------------------------------
        # DISPLAY DETECTION STATUS
        # --------------------------------------------------

        cv2.putText(
            frame,
            f"Hands: {hands_detected}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Faces: {faces_detected}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Upper Body: {'Detected' if upper_body_detected else 'Not Detected'}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

        cv2.imshow(
            "Connect Through Signs - Full Landmark Detection",
            frame
        )


        # --------------------------------------------------
        # KEYBOARD CONTROLS
        # --------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        # Press P to test feature extraction
        if key == ord("p"):

            print("\n--- Full Keypoint Extraction Test ---")

            print("Hands detected:", hands_detected)
            print("Faces detected:", faces_detected)
            print("Upper body detected:", upper_body_detected)

            print("Vector shape:", full_keypoints.shape)
            print("Total features:", full_keypoints.size)

            print("Data type:", full_keypoints.dtype)

            print(
                "Non-zero values:",
                np.count_nonzero(full_keypoints)
            )

            print(
                "Hand features:",
                np.count_nonzero(full_keypoints[:126])
            )

            print(
                "Face features:",
                np.count_nonzero(full_keypoints[126:153])
            )

            print(
                "Upper body features:",
                np.count_nonzero(full_keypoints[153:171])
            )


        # Press Q to quit
        if key == ord("q"):
            break


    # --------------------------------------------------
    # RELEASE RESOURCES
    # --------------------------------------------------

    cap.release()
    cv2.destroyAllWindows()

    print("Full landmark detection stopped.")
