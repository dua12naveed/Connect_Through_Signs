
import argparse
import csv
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ML_DIR = PROJECT_ROOT / "ml"
BASE_DIR = ML_DIR / "external" / "MS-ASL"

MANIFEST_PATH = BASE_DIR / "segments_manifest.csv"
DEFAULT_OUTPUT_DIR = ML_DIR / "data" / "msasl"

FRAMES_PER_VIDEO = 30
FEATURES_PER_FRAME = 171

sys.path.insert(0, str(ML_DIR))
from utils import extract_full_keypoints


# --------------------------------------------------
# ARGUMENTS
# --------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--output-dir",
    default=str(DEFAULT_OUTPUT_DIR)
)

parser.add_argument(
    "--limit-per-split",
    type=int,
    default=None
)

parser.add_argument(
    "--overwrite",
    action="store_true"
)

args = parser.parse_args()

OUTPUT_DIR = Path(args.output_dir)

if not OUTPUT_DIR.is_absolute():
    OUTPUT_DIR = PROJECT_ROOT / OUTPUT_DIR

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_files = [
    OUTPUT_DIR / "train.npz",
    OUTPUT_DIR / "val.npz",
    OUTPUT_DIR / "test.npz",
    OUTPUT_DIR / "extraction_report.csv",
]

if not args.overwrite and any(path.exists() for path in output_files):
    raise SystemExit(
        "Output files already exist. Choose another output directory "
        "or use --overwrite intentionally."
    )


# --------------------------------------------------
# MEDIAPIPE DETECTOR SETUP
# --------------------------------------------------

MODEL_DIR = ML_DIR / "models"

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode

hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_DIR / "hand_landmarker.task")
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
)

face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_DIR / "face_landmarker.task")
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
)

pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_DIR / "pose_landmarker.task")
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
)


# --------------------------------------------------
# MANIFEST AND CLIP PATHS
# --------------------------------------------------

def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    with open(
        MANIFEST_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    selected = []

    for row in rows:
        split = row["split"].strip().lower()
        sign = row["sign"].strip().lower()

        if split not in ("train", "val", "test"):
            continue

        if sign not in ("yes", "thank you"):
            continue

        row["split"] = split
        row["sign"] = sign

        selected.append(row)

    return selected


def get_clip_path(row):
    sign_folder = row["sign"].replace(" ", "_")

    filename = (
        f"{row['segment_id']}_{row['video_id']}.mp4"
    )

    return (
        BASE_DIR
        / "segments"
        / row["split"]
        / sign_folder
        / filename
    )


# --------------------------------------------------
# VIDEO FEATURE EXTRACTION
# --------------------------------------------------

def process_video(
    clip_path,
    hand_detector,
    face_detector,
    pose_detector,
    timestamp_offset
):
    capture = cv2.VideoCapture(str(clip_path))

    if not capture.isOpened():
        raise RuntimeError("Could not open video")

    frames = []

    while True:
        success, frame = capture.read()

        if not success:
            break

        frames.append(frame)

    capture.release()

    if len(frames) < 2:
        raise RuntimeError("Video has too few readable frames")

    indices = np.linspace(
        0,
        len(frames) - 1,
        FRAMES_PER_VIDEO,
        dtype=int
    )

    features = []

    hand_count = 0
    face_count = 0
    pose_count = 0

    previous_timestamp = timestamp_offset - 1

    fps = cv2.VideoCapture(str(clip_path)).get(
        cv2.CAP_PROP_FPS
    )

    if not fps or fps <= 0:
        fps = 30.0

    for position, frame_index in enumerate(indices):

        frame = frames[frame_index]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb = np.ascontiguousarray(rgb)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        proposed_timestamp = (
            timestamp_offset + int(position * 1000 / fps)
        )

        timestamp = max(
            proposed_timestamp,
            previous_timestamp + 1
        )

        previous_timestamp = timestamp

        hand_result = hand_detector.detect_for_video(
            image, timestamp
        )

        face_result = face_detector.detect_for_video(
            image, timestamp
        )

        pose_result = pose_detector.detect_for_video(
            image, timestamp
        )

        if hand_result.hand_landmarks:
            hand_count += 1

        if face_result.face_landmarks:
            face_count += 1

        if pose_result.pose_landmarks:
            pose_count += 1

        keypoints = extract_full_keypoints(
            hand_result,
            face_result,
            pose_result
        )

        if keypoints.shape != (FEATURES_PER_FRAME,):
            raise ValueError(
                f"Unexpected feature shape: {keypoints.shape}"
            )

        if not np.all(np.isfinite(keypoints)):
            raise ValueError("Non-finite feature values detected")

        features.append(keypoints)

    next_timestamp = previous_timestamp + 1000

    sequence = np.asarray(
        features,
        dtype=np.float32
    )

    if sequence.shape != (
        FRAMES_PER_VIDEO,
        FEATURES_PER_FRAME
    ):
        raise ValueError(
            f"Unexpected sequence shape: {sequence.shape}"
        )

    padding_frames = (
        FRAMES_PER_VIDEO - len(np.unique(indices))
    )

    detection_stats = [
        hand_count,
        face_count,
        pose_count
    ]

    return (
        sequence,
        detection_stats,
        padding_frames,
        len(frames),
        next_timestamp
    )


# --------------------------------------------------
# DATASET PROCESSING
# --------------------------------------------------

def process_split(
    split,
    rows,
    hand_detector,
    face_detector,
    pose_detector,
    timestamp_offset,
    report
):
    X = []
    y = []

    segment_ids = []
    video_ids = []
    signer_ids = []
    video_paths = []
    detection_stats = []
    padding_frames = []

    split_rows = [
        row for row in rows
        if row["split"] == split
    ]

    if args.limit_per_split is not None:
        split_rows = split_rows[:args.limit_per_split]

    print(f"\nProcessing {split.upper()}: {len(split_rows)} clips")

    for number, row in enumerate(split_rows, start=1):

        clip_path = get_clip_path(row)

        print(
            f"[{number}/{len(split_rows)}] "
            f"{row['sign'].upper()} | {row['segment_id']}"
        )

        report_row = {
            "split": split,
            "sign": row["sign"],
            "segment_id": row["segment_id"],
            "video_id": row["video_id"],
            "signer_id": row["signer_id"],
            "clip_path": str(clip_path),
            "status": "failed",
            "frames": 0,
            "padding_frames": 0,
            "hands_detected": 0,
            "faces_detected": 0,
            "poses_detected": 0,
            "error": ""
        }

        try:
            if not clip_path.exists():
                raise FileNotFoundError("Cropped clip not found")

            (
                sequence,
                stats,
                padding,
                original_frames,
                timestamp_offset
            ) = process_video(
                clip_path,
                hand_detector,
                face_detector,
                pose_detector,
                timestamp_offset
            )

            X.append(sequence)

            y.append(
                "YES" if row["sign"] == "yes" else "THANK YOU"
            )

            segment_ids.append(row["segment_id"])
            video_ids.append(row["video_id"])
            signer_ids.append(row["signer_id"])
            video_paths.append(str(clip_path))

            detection_stats.append(stats)
            padding_frames.append(padding)

            report_row.update({
                "status": "success",
                "frames": original_frames,
                "padding_frames": padding,
                "hands_detected": stats[0],
                "faces_detected": stats[1],
                "poses_detected": stats[2]
            })

        except Exception as error:
            report_row["error"] = str(error)
            print(f"  FAILED: {error}")

        report.append(report_row)

    if not X:
        raise RuntimeError(
            f"No clips were successfully extracted for {split}"
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=str)

    stats_array = np.asarray(
        detection_stats,
        dtype=np.int32
    )

    np.savez_compressed(
        OUTPUT_DIR / f"{split}.npz",
        X=X,
        y=y,
        segment_ids=np.asarray(segment_ids, dtype=str),
        video_ids=np.asarray(video_ids, dtype=str),
        signer_ids=np.asarray(signer_ids, dtype=str),
        video_paths=np.asarray(video_paths, dtype=str),
        detection_stats=stats_array,
        detection_stat_names=np.asarray(
            ["hands", "faces", "poses"]
        ),
        padding_frames=np.asarray(
            padding_frames,
            dtype=np.int32
        )
    )

    print(f"\nSaved: {OUTPUT_DIR / f'{split}.npz'}")
    print("X shape:", X.shape)
    print("YES:", np.sum(y == "YES"))
    print("THANK YOU:", np.sum(y == "THANK YOU"))

    return timestamp_offset


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    rows = load_manifest()

    print("=" * 55)
    print("MS-ASL FEATURE EXTRACTION")
    print("=" * 55)

    print("Manifest records:", len(rows))

    for split in ("train", "val", "test"):
        split_rows = [
            row for row in rows
            if row["split"] == split
        ]

        print(
            f"{split.upper()}: "
            f"{sum(r['sign'] == 'yes' for r in split_rows)} YES | "
            f"{sum(r['sign'] == 'thank you' for r in split_rows)} THANK YOU"
        )

    report = []
    timestamp_offset = 0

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

        for split in ("train", "val", "test"):

            timestamp_offset = process_split(
                split,
                rows,
                hand_detector,
                face_detector,
                pose_detector,
                timestamp_offset,
                report
            )

    report_path = OUTPUT_DIR / "extraction_report.csv"

    if report:
        with open(
            report_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(report[0].keys())
            )
            writer.writeheader()
            writer.writerows(report)

    successful = sum(
        item["status"] == "success"
        for item in report
    )

    failed = len(report) - successful

    print("\n" + "=" * 55)
    print("EXTRACTION COMPLETE")
    print("=" * 55)
    print("Successful clips:", successful)
    print("Failed clips:", failed)
    print("Output folder:", OUTPUT_DIR)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
