
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

samples = {
    "YES": BASE_DIR / "train_landmark_files" / "32319" / "1019705591.parquet",
    "THANK YOU": BASE_DIR / "train_landmark_files" / "30680" / "1005102931.parquet"
}

for sign, path in samples.items():

    print("\n" + "=" * 60)
    print(sign)
    print("=" * 60)

    df = pd.read_parquet(path)

    for landmark_type in ["face", "left_hand", "right_hand", "pose"]:

        subset = df[df["type"] == landmark_type]

        print(f"\n{landmark_type.upper()}")

        print("Unique landmark indices:",
              sorted(subset["landmark_index"].unique().tolist()))

        print("Index count:",
              subset["landmark_index"].nunique())

        print("Missing coordinate rows:",
              subset[["x", "y", "z"]].isnull().any(axis=1).sum())

        print("Total rows:", len(subset))

        print("Missing values by coordinate:")
        print(subset[["x", "y", "z"]].isnull().sum())

print("\nInspection completed.")
