
import argparse
import cv2
import mediapipe as mp
import numpy as np

from pathlib import Path
from utils import extract_full_keypoints


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VIDEO_FOLDER = PROJECT_ROOT / "ml" / "external" / "wlasl" / "videos"
MODEL_FOLDER = PROJECT_ROOT / "ml" / "models"

HAND_MODEL = MODEL_FOLDER / "hand_landmarker.task"
FACE_MODEL = MODEL_FOLDER / "face_landmarker.task"
POSE_MODEL = MODEL_FOLDER / "pose_landmarker.task"

FRAMES_PER_VIDEO = 30
FEATURES_PER_FRAME = 171

SIGN_LABELS = {
    "no": "NO",
    "yes": "YES",
    "thank_you": "THANK YOU"
}


# --------------------------------------------------
# PROCESS ONE VIDEO
# --------------------------------------------------

def process_video(
    video_path,
    hand_detector,
    face_detector,
    pose_detector,
    timestamp_offset
):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open: {video_path.name}")
        return None, None, None, timestamp_offset

    fps = cap.get(cv2.CAP_PROP_FPS)
    reported_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0:
        print(f"Invalid FPS: {video_path.name}")
        cap.release()
        return None, None, None, timestamp_offset

    # Read all successfully decoded frames sequentially.
    decoded_frames = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        decoded_frames.append(frame)

    cap.release()

    actual_frames = len(decoded_frames)

    print(
        f"    Reported frames: {reported_frames} | "
        f"Decoded frames: {actual_frames}"
    )

    if actual_frames < 2:
        print(f"    Not enough usable frames: {video_path.name}")
        return None, None, None, timestamp_offset

    # Select 30 evenly spaced frames from the ACTUAL decoded frames.
    selected_indices = np.linspace(
        0,
        actual_frames - 1,
        FRAMES_PER_VIDEO,
        dtype=int
    )

    # Count repeated selections caused by padding.
    padding_count = (
        FRAMES_PER_VIDEO - len(np.unique(selected_indices))
    )

    if padding_count > 0:
        print(
            f"    Padding: {padding_count} repeated frame selections"
        )

    sequence = []

    hands_detected = 0
    faces_detected = 0
    poses_detected = 0

    previous_timestamp = timestamp_offset - 1

    # Process selected frames using MediaPipe.
    for frame_index in selected_indices:

        frame = decoded_frames[int(frame_index)]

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

        # Generate globally increasing timestamps.
        timestamp_ms = timestamp_offset + int(
            frame_index * 1000 / fps
        )

        # Repeated frames must still receive unique timestamps.
        if timestamp_ms <= previous_timestamp:
            timestamp_ms = previous_timestamp + 1

        previous_timestamp = timestamp_ms

        # Run all three MediaPipe detectors.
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

        # Count successful detections.
        if hand_results.hand_landmarks:
            hands_detected += 1

        if face_results.face_landmarks:
            faces_detected += 1

        if pose_results.pose_landmarks:
            poses_detected += 1

        # Extract 171 features.
        keypoints = extract_full_keypoints(
            hand_results,
            face_results,
            pose_results
        )

        if keypoints.shape != (FEATURES_PER_FRAME,):

            print(
                f"    Unexpected feature shape: "
                f"{keypoints.shape}"
            )

            next_timestamp = max(
                timestamp_offset + int(
                    actual_frames * 1000 / fps
                ) + 1,
                previous_timestamp + 1
            )

            return None, None, None, next_timestamp

        sequence.append(keypoints)

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    if sequence.shape != (
        FRAMES_PER_VIDEO,
        FEATURES_PER_FRAME
    ):

        print(
            f"    Incorrect sequence shape: {sequence.shape}"
        )

        next_timestamp = max(
            timestamp_offset + int(
                actual_frames * 1000 / fps
            ) + 1,
            previous_timestamp + 1
        )

        return None, None, None, next_timestamp

    statistics = {
        "hands": hands_detected,
        "faces": faces_detected,
        "poses": poses_detected
    }

    next_timestamp = max(
        timestamp_offset + int(
            actual_frames * 1000 / fps
        ) + 1,
        previous_timestamp + 1
    )

    return sequence, statistics, padding_count, next_timestamp


# --------------------------------------------------
# MAIN DATASET BUILDER
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit-per-sign",
        type=int,
        default=None,
        help="Maximum videos to check per sign"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="ml/data/wlasl_3_signs.npz"
    )

    args = parser.parse_args()

    # Verify MediaPipe model files.
    for model_path in [
        HAND_MODEL,
        FACE_MODEL,
        POSE_MODEL
    ]:

        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {model_path}"
            )

    output_path = PROJECT_ROOT / args.output

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # LOAD EXISTING DATASET
    # --------------------------------------------------

    if output_path.exists():

        print("\nLoading existing dataset...")

        with np.load(output_path, allow_pickle=False) as data:

            X = data["X"].copy()
            y = data["y"].copy()
            video_paths = data["video_paths"].copy()
            detection_stats = data["detection_stats"].copy()

            if "padding_frames" in data.files:
                padding_frames = data["padding_frames"].copy()
            else:
                padding_frames = np.zeros(
                    len(y),
                    dtype=np.int32
                )

        print("Existing dataset shape:", X.shape)
        print("Existing videos:", len(y))

    else:

        raise FileNotFoundError(
            "Existing dataset was not found. "
            "This recovery script expects the previous "
            "23-video dataset to exist."
        )

    # Verify the existing dataset structure.
    if X.ndim != 3 or X.shape[1:] != (
        FRAMES_PER_VIDEO,
        FEATURES_PER_FRAME
    ):
        raise ValueError(
            f"Unexpected existing dataset shape: {X.shape}"
        )

    if len(y) != len(video_paths):
        raise ValueError("Existing labels and video paths do not match.")

    if len(y) != len(detection_stats):
        raise ValueError("Existing detection statistics do not match.")

    if len(y) != len(padding_frames):
        raise ValueError("Existing padding metadata does not match.")

    # Keep a record of already processed videos.
    existing_paths = set(
        str(path) for path in video_paths
    )

    # --------------------------------------------------
    # CONFIGURE MEDIAPIPE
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
        num_faces=1
    )

    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(POSE_MODEL)
        ),
        running_mode=RunningMode.VIDEO,
        num_poses=1
    )

    new_sequences = []
    new_labels = []
    new_video_paths = []
    new_detection_stats = []
    new_padding_frames = []

    skipped_videos = []

    # MediaPipe VIDEO mode needs increasing timestamps.
    # Use a fresh timestamp range for this recovery batch.
    timestamp_offset = 0

    print("\nCTS DATASET RECOVERY")
    print("=" * 55)

    # --------------------------------------------------
    # PROCESS ONLY MISSING VIDEOS
    # --------------------------------------------------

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

        for folder_name, label in SIGN_LABELS.items():

            sign_folder = VIDEO_FOLDER / folder_name

            if not sign_folder.exists():
                print(f"Folder missing: {sign_folder}")
                continue

            videos = sorted(
                sign_folder.glob("*.mp4")
            )

            if args.limit_per_sign is not None:
                videos = videos[:args.limit_per_sign]

            print(f"\nChecking {label}...")

            for video_path in videos:

                relative_path = str(
                    video_path.relative_to(PROJECT_ROOT)
                )

                # Do not reprocess the existing 23 videos.
                if relative_path in existing_paths:
                    continue

                print(f"\n  Recovering {video_path.name}...")

                (
                    sequence,
                    stats,
                    padding_count,
                    next_timestamp
                ) = process_video(
                    video_path,
                    hand_detector,
                    face_detector,
                    pose_detector,
                    timestamp_offset
                )

                timestamp_offset = next_timestamp

                if sequence is None:

                    skipped_videos.append(
                        f"{label}: {video_path.name}"
                    )

                    print("    Recovery failed.")
                    continue

                new_sequences.append(sequence)
                new_labels.append(label)
                new_video_paths.append(relative_path)

                new_detection_stats.append([
                    stats["hands"],
                    stats["faces"],
                    stats["poses"]
                ])

                new_padding_frames.append(padding_count)

                print(
                    f"    Recovered: {sequence.shape} | "
                    f"Hands: {stats['hands']}/30 | "
                    f"Faces: {stats['faces']}/30 | "
                    f"Poses: {stats['poses']}/30"
                )

                existing_paths.add(relative_path)

    # --------------------------------------------------
    # APPEND RECOVERED VIDEOS
    # --------------------------------------------------

    if new_sequences:

        X = np.concatenate(
            [
                X,
                np.asarray(new_sequences, dtype=np.float32)
            ],
            axis=0
        )

        y = np.concatenate(
            [
                y,
                np.asarray(new_labels)
            ]
        )

        video_paths = np.concatenate(
            [
                video_paths,
                np.asarray(new_video_paths)
            ]
        )

        detection_stats = np.concatenate(
            [
                detection_stats,
                np.asarray(new_detection_stats, dtype=np.int32)
            ],
            axis=0
        )

        padding_frames = np.concatenate(
            [
                padding_frames,
                np.asarray(new_padding_frames, dtype=np.int32)
            ]
        )

    # --------------------------------------------------
    # SAVE FINAL DATASET
    # --------------------------------------------------

    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        video_paths=video_paths,
        detection_stats=detection_stats,
        padding_frames=padding_frames
    )

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("DATASET RECOVERY COMPLETE")
    print("=" * 55)

    print("Dataset shape:", X.shape)
    print("Videos in dataset:", len(y))
    print("Frames per video:", X.shape[1])
    print("Features per frame:", X.shape[2])

    print("\nVideos per sign:")

    for label in SIGN_LABELS.values():
        print(
            f"{label}: {np.sum(y == label)}"
        )

    print(
        "\nNewly recovered videos:",
        len(new_sequences)
    )

    print(
        "Videos requiring repeated frames:",
        np.sum(padding_frames > 0)
    )

    for path, count in zip(video_paths, padding_frames):
        if count > 0:
            print(
                f"  {Path(path).name}: "
                f"{count} repeated frame selections"
            )

    print("\nStill skipped:", len(skipped_videos))

    for video in skipped_videos:
        print("  -", video)

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
