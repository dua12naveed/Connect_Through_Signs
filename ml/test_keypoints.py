
import numpy as np
from utils import extract_keypoints, extract_full_keypoints


# --------------------------------------------------
# SIMULATE MEDIAPIPE RESULTS
# --------------------------------------------------

class FakeResults:
    hand_landmarks = []
    handedness = []
    face_landmarks = []
    pose_landmarks = []


hand_results = FakeResults()
face_results = FakeResults()
pose_results = FakeResults()


# --------------------------------------------------
# TEST 1: EXISTING HAND EXTRACTOR
# --------------------------------------------------

hand_keypoints = extract_keypoints(hand_results)

print("\n--- Hand Extraction Test ---")
print("Shape:", hand_keypoints.shape)
print("Features:", hand_keypoints.size)
print("Data type:", hand_keypoints.dtype)
print("All zeros:", np.all(hand_keypoints == 0))

assert hand_keypoints.shape == (126,)
assert hand_keypoints.dtype == np.float32
assert np.all(hand_keypoints == 0)

print("Hand extraction test passed!")


# --------------------------------------------------
# TEST 2: COMBINED EXTRACTOR
# --------------------------------------------------

full_keypoints = extract_full_keypoints(
    hand_results,
    face_results,
    pose_results
)

print("\n--- Full Extraction Test ---")
print("Shape:", full_keypoints.shape)
print("Total features:", full_keypoints.size)
print("Data type:", full_keypoints.dtype)
print("All zeros:", np.all(full_keypoints == 0))

assert full_keypoints.shape == (171,)
assert full_keypoints.dtype == np.float32
assert np.all(full_keypoints == 0)

print("\nAll tests passed!")
print("Hand extractor: 126 features")
print("Combined extractor: 171 features")
