
from pathlib import Path
import shutil
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MSASL_DIR = PROJECT_ROOT / "ml" / "data" / "msasl"
WLASL_PATH = PROJECT_ROOT / "ml" / "data" / "wlasl_3_signs.npz"

OUTPUT_DIR = PROJECT_ROOT / "ml" / "data" / "combined"

EXPECTED_LABELS = {"YES", "THANK YOU"}


def load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(str)

    if X.ndim != 3 or X.shape[1:] != (30, 171):
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if len(X) != len(y):
        raise ValueError("Feature and label counts do not match.")

    return X, y


print("\nCTS EXPERIMENT C: DATASET PREPARATION")
print("=" * 55)

# --------------------------------------------------
# 1. LOAD MS-ASL TRAINING DATA
# --------------------------------------------------

print("\nLoading MS-ASL training data...")

X_msasl, y_msasl = load_dataset(
    MSASL_DIR / "train.npz"
)

print("MS-ASL training samples:", len(X_msasl))

# --------------------------------------------------
# 2. LOAD AND FILTER WLASL
# --------------------------------------------------

print("\nLoading WLASL data...")

X_wlasl, y_wlasl = load_dataset(WLASL_PATH)

mask = np.isin(y_wlasl, list(EXPECTED_LABELS))

X_wlasl_selected = X_wlasl[mask]
y_wlasl_selected = y_wlasl[mask]

print("Original WLASL samples:", len(X_wlasl))
print("Selected WLASL samples:", len(X_wlasl_selected))
print("Excluded NO samples:", np.sum(y_wlasl == "NO"))

# --------------------------------------------------
# 3. VALIDATE LABELS
# --------------------------------------------------

for name, labels in [
    ("MS-ASL", y_msasl),
    ("WLASL", y_wlasl_selected)
]:
    actual = set(labels.tolist())

    if actual != EXPECTED_LABELS:
        raise ValueError(
            f"{name} has unexpected labels: {actual}"
        )

# --------------------------------------------------
# 4. COMBINE TRAINING DATA
# --------------------------------------------------

print("\nCombining training samples...")

X_combined = np.concatenate(
    [X_msasl, X_wlasl_selected],
    axis=0
)

y_combined = np.concatenate(
    [y_msasl, y_wlasl_selected],
    axis=0
)

source_dataset = np.concatenate([
    np.full(len(y_msasl), "MS-ASL"),
    np.full(len(y_wlasl_selected), "WLASL")
])

# --------------------------------------------------
# 5. SHUFFLE TRAINING DATA
# --------------------------------------------------

rng = np.random.default_rng(42)

indices = rng.permutation(len(X_combined))

X_combined = X_combined[indices]
y_combined = y_combined[indices]
source_dataset = source_dataset[indices]

# --------------------------------------------------
# 6. SAVE COMBINED DATASET
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT_DIR / "train.npz",
    X=X_combined,
    y=y_combined,
    source_dataset=source_dataset
)

# Keep original MS-ASL validation and test splits unchanged.
for split in ["val", "test"]:
    source = MSASL_DIR / f"{split}.npz"
    destination = OUTPUT_DIR / f"{split}.npz"

    shutil.copy2(source, destination)

# --------------------------------------------------
# 7. REPORT
# --------------------------------------------------

print("\nEXPERIMENT C DATASET SUMMARY")
print("=" * 55)

print("Combined training samples:", len(X_combined))

for label in sorted(EXPECTED_LABELS):
    print(f"\n{label}:")
    print("  MS-ASL:", np.sum(y_msasl == label))
    print("  WLASL:", np.sum(y_wlasl_selected == label))
    print("  Combined:", np.sum(y_combined == label))

print("\nTraining source counts:")
for source in ["MS-ASL", "WLASL"]:
    print(source, ":", np.sum(source_dataset == source))

print("\nValidation samples:", len(load_dataset(OUTPUT_DIR / "val.npz")[0]))
print("Test samples:", len(load_dataset(OUTPUT_DIR / "test.npz")[0]))

print("\nSaved files:")
print(OUTPUT_DIR / "train.npz")
print(OUTPUT_DIR / "val.npz")
print(OUTPUT_DIR / "test.npz")

print("\nExperiment C dataset preparation completed!")
