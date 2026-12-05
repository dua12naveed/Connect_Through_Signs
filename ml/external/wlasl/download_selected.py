
import json
import csv
import urllib.request

from pathlib import Path
from urllib.parse import quote


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

METADATA_FILE = Path("ml/external/wlasl/samples.json")
OUTPUT_FOLDER = Path("ml/external/wlasl/videos")
MANIFEST_FILE = OUTPUT_FOLDER / "manifest.csv"

TARGET_SIGNS = {
    "YES": "yes",
    "THANK YOU": "thank_you",
}

TARGET_COUNT_PER_SIGN = 50

BASE_URL = (
    "https://huggingface.co/datasets/Voxel51/WLASL/"
    "resolve/main/"
)


# --------------------------------------------------
# LOAD METADATA
# --------------------------------------------------

print("\nLoading WLASL metadata...")

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

records = next(iter(data.values()))

print("Total metadata records:", len(records))


# --------------------------------------------------
# LOAD EXISTING MANIFEST
# --------------------------------------------------

manifest_entries = {}

if MANIFEST_FILE.exists():

    with open(MANIFEST_FILE, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row.get("local_path"):
                manifest_entries[row["local_path"]] = row


# --------------------------------------------------
# SELECT UNIQUE VIDEOS
# --------------------------------------------------

selected_by_sign = {
    label: []
    for label in TARGET_SIGNS.values()
}

seen_files = {
    label: set()
    for label in TARGET_SIGNS.values()
}

for record in records:

    original_label = (
        record.get("gloss", {})
        .get("label", "")
        .strip()
        .upper()
    )

    if original_label not in TARGET_SIGNS:
        continue

    label = TARGET_SIGNS[original_label]

    source_path = record.get("filepath")

    if not source_path:
        continue

    filename = Path(source_path).name

    if filename in seen_files[label]:
        continue

    seen_files[label].add(filename)
    selected_by_sign[label].append(record)


# --------------------------------------------------
# CREATE FOLDERS
# --------------------------------------------------

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

for label in TARGET_SIGNS.values():
    (OUTPUT_FOLDER / label).mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# DOWNLOAD FUNCTION
# --------------------------------------------------

def download_video(record, label):

    source_path = record["filepath"]

    expected_size = (
        record.get("metadata", {})
        .get("size_bytes", 0)
    )

    filename = Path(source_path).name

    output_file = OUTPUT_FOLDER / label / filename
    temp_file = output_file.with_suffix(".mp4.part")

    url = BASE_URL + quote(source_path, safe="/")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    try:

        with urllib.request.urlopen(request, timeout=120) as response:

            with open(temp_file, "wb") as video_file:

                while True:

                    chunk = response.read(1024 * 1024)

                    if not chunk:
                        break

                    video_file.write(chunk)

        actual_size = temp_file.stat().st_size

        if actual_size == 0:
            raise ValueError("Downloaded file is empty.")

        if expected_size and actual_size != expected_size:
            raise ValueError(
                f"Size mismatch: expected {expected_size}, "
                f"received {actual_size}"
            )

        temp_file.replace(output_file)

        return output_file, actual_size

    except Exception:

        if temp_file.exists():
            temp_file.unlink()

        raise


# --------------------------------------------------
# PROCESS EACH SIGN
# --------------------------------------------------

total_new_downloads = 0
total_failed = 0
total_new_bytes = 0

print("\n" + "=" * 60)
print("TARGETED WLASL DOWNLOAD")
print("=" * 60)

for original_label, label in TARGET_SIGNS.items():

    print(f"\nSIGN: {original_label}")
    print("-" * 50)

    label_folder = OUTPUT_FOLDER / label

    # Count actual files only once.
    existing_files = {
        file.name
        for file in label_folder.glob("*.mp4")
        if file.is_file() and file.stat().st_size > 0
    }

    print("Existing videos:", len(existing_files))
    print("Available in metadata:", len(selected_by_sign[label]))
    print("Target:", TARGET_COUNT_PER_SIGN)

    new_for_sign = 0

    for record in selected_by_sign[label]:

        if len(existing_files) >= TARGET_COUNT_PER_SIGN:
            break

        filename = Path(record["filepath"]).name
        output_file = label_folder / filename

        expected_size = (
            record.get("metadata", {})
            .get("size_bytes", 0)
        )

        # Do not count an existing file twice.
        if output_file.exists():

            actual_size = output_file.stat().st_size

            if actual_size > 0 and (
                not expected_size or actual_size == expected_size
            ):

                existing_files.add(filename)

                relative_path = str(output_file)

                manifest_entries[relative_path] = {
                    "label": label,
                    "source_path": record["filepath"],
                    "local_path": relative_path,
                    "expected_bytes": expected_size,
                    "downloaded_bytes": actual_size,
                }

                continue

        print(f"Downloading: {filename}")

        try:

            downloaded_file, actual_size = download_video(
                record,
                label
            )

            existing_files.add(filename)

            relative_path = str(downloaded_file)

            manifest_entries[relative_path] = {
                "label": label,
                "source_path": record["filepath"],
                "local_path": relative_path,
                "expected_bytes": expected_size,
                "downloaded_bytes": actual_size,
            }

            new_for_sign += 1
            total_new_downloads += 1
            total_new_bytes += actual_size

            print("    Download successful!")

        except Exception as error:

            total_failed += 1
            print("    Download failed:", error)

    print("\nFinal video count:", len(existing_files))
    print("New downloads:", new_for_sign)

    if len(existing_files) < TARGET_COUNT_PER_SIGN:
        print("NOTICE: Available metadata did not reach the target.")


# --------------------------------------------------
# SAVE MANIFEST
# --------------------------------------------------

fieldnames = [
    "label",
    "source_path",
    "local_path",
    "expected_bytes",
    "downloaded_bytes",
]

with open(
    MANIFEST_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(manifest_entries.values())


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("DOWNLOAD SUMMARY")
print("=" * 60)

for label in TARGET_SIGNS.values():

    folder = OUTPUT_FOLDER / label

    count = len([
        file for file in folder.glob("*.mp4")
        if file.is_file() and file.stat().st_size > 0
    ])

    print(f"{label.upper()}: {count} videos")

print("\nNew downloads:", total_new_downloads)
print("Failed downloads:", total_failed)

print(
    "New download size:",
    f"{total_new_bytes / (1024 * 1024):.2f} MB"
)

print("Manifest:", MANIFEST_FILE)
print("\nDownload process completed.")
