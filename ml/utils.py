
import numpy as np


# --------------------------------------------------
# 1. HAND LANDMARK EXTRACTION
# --------------------------------------------------

def extract_keypoints(results):
    """
    Extract landmarks for two hands.

    Each hand:
        21 landmarks × 3 coordinates = 63 values

    Both hands:
        126 values
    """

    left_hand = np.zeros(63, dtype=np.float32)
    right_hand = np.zeros(63, dtype=np.float32)

    if results.hand_landmarks:

        for i, hand_landmarks in enumerate(results.hand_landmarks):

            hand_data = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
                dtype=np.float32
            ).flatten()

            handedness = results.handedness[i][0].category_name.lower()

            if handedness == "left":
                left_hand = hand_data

            elif handedness == "right":
                right_hand = hand_data

    return np.concatenate([left_hand, right_hand])


# --------------------------------------------------
# 2. FACE LANDMARK EXTRACTION
# --------------------------------------------------

FACE_INDICES = [
    1, 10, 13, 14, 33, 61, 152, 263, 291
]


def extract_face_keypoints(face_results):
    """
    Extract selected facial landmarks.

    9 landmarks × 3 coordinates = 27 values.

    Missing face = 27 zeros.
    """

    face_data = np.zeros(27, dtype=np.float32)

    if face_results.face_landmarks:

        face_landmarks = face_results.face_landmarks[0]

        selected_points = []

        for index in FACE_INDICES:

            landmark = face_landmarks[index]

            selected_points.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        face_data = np.array(selected_points, dtype=np.float32)

    return face_data


# --------------------------------------------------
# 3. UPPER BODY LANDMARK EXTRACTION
# --------------------------------------------------

UPPER_BODY_INDICES = [
    11, 12, 13, 14, 15, 16
]


def extract_upper_body_keypoints(pose_results):
    """
    Extract only upper-body joints:

    11 = Left shoulder
    12 = Right shoulder
    13 = Left elbow
    14 = Right elbow
    15 = Left wrist
    16 = Right wrist

    6 landmarks × 3 coordinates = 18 values.

    Missing pose = 18 zeros.
    """

    body_data = np.zeros(18, dtype=np.float32)

    if pose_results.pose_landmarks:

        pose_landmarks = pose_results.pose_landmarks[0]

        selected_points = []

        for index in UPPER_BODY_INDICES:

            landmark = pose_landmarks[index]

            selected_points.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        body_data = np.array(selected_points, dtype=np.float32)

    return body_data


# --------------------------------------------------
# 4. COMBINED FEATURE EXTRACTION
# --------------------------------------------------

def extract_full_keypoints(hand_results, face_results, pose_results):
    """
    Combine hands, face and upper-body landmarks.

    Hands:      126 values
    Face:        27 values
    Upper body:  18 values

    Total:      171 values per frame.
    """

    hand_data = extract_keypoints(hand_results)

    face_data = extract_face_keypoints(face_results)

    body_data = extract_upper_body_keypoints(pose_results)

    full_keypoints = np.concatenate([
        hand_data,
        face_data,
        body_data
    ])

    return full_keypoints
