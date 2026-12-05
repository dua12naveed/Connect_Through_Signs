
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

samples = {
    "YES": BASE_DIR / "train_landmark_files" / "32319" / "1019705591.parquet",
    "THANK YOU": BASE_DIR / "train_landmark_files" / "30680" / "1005102931.parquet"
}

for sign, path in samples.items():

    df = pd.read_parquet(path)

    print("\n" + "=" * 65)
    print(sign, "- SELECTED POSE LANDMARKS")
    print("=" * 65)

    pose = df[
        (df["type"] == "pose") &
        (df["landmark_index"].isin([11, 12, 13, 14, 15, 16]))
    ]

    summary = pose.groupby("landmark_index").agg(
        x_min=("x", "min"),
        x_max=("x", "max"),
        y_min=("y", "min"),
        y_max=("y", "max"),
        z_min=("z", "min"),
        z_max=("z", "max"),
        valid_frames=("x", "count")
    )

    print(summary.to_string())

    print("\nFirst frame selected pose coordinates:")

    first_frame = pose[pose["frame"] == pose["frame"].min()]

    print(
        first_frame[
            ["landmark_index", "x", "y", "z"]
        ].to_string(index=False)
    )

print("\nPose coordinate inspection completed.")
