import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "train.csv"

print("=" * 60)
print("GOOGLE ASL DATASET INSPECTION")
print("=" * 60)

df = pd.read_csv(CSV_PATH)

print("\nTotal samples:", len(df))
print("\nColumns:", df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nLooking for YES and THANK YOU...")

for sign in ["yes", "thankyou"]:
    selected = df[df["sign"] == sign]

    print(f"\n{'-' * 40}")
    print("SIGN:", sign.upper())
    print("Samples:", len(selected))

    if "participant_id" in df.columns:
        print(
            "Unique participants:",
            selected["participant_id"].nunique()
        )

    if "path" in df.columns:
        print(
            "Unique Parquet files:",
            selected["path"].nunique()
        )

        print("Parquet paths:")
        print(selected["path"].drop_duplicates().to_string(index=False))

print("\nInspection completed.")
