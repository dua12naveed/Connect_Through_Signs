
import argparse
import csv
import json
import shutil
from pathlib import Path

import yt_dlp
from yt_dlp.utils import DownloadError


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MANIFEST_FILE = BASE_DIR / "download_manifest.json"
VIDEO_DIR = BASE_DIR / "videos"
REPORT_FILE = BASE_DIR / "download_report.csv"
OLD_REPORT_FILE = BASE_DIR / "download_report_previous.csv"

VIDEO_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {
    ".mp4", ".webm", ".mkv", ".mov", ".flv", ".3gp"
}

MAX_STORAGE_GB = 1.8

REPORT_COLUMNS = ["video_id", "status", "file", "error"]


# --------------------------------------------------
# COMMAND-LINE ARGUMENTS
# --------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument(
    "--limit",
    type=int,
    default=0,
    help="Number of videos to process. 0 means all videos."
)
args = parser.parse_args()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_video_file(video_id):
    for path in VIDEO_DIR.glob(f"{video_id}.*"):
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return path
    return None


def get_storage_bytes():
    return sum(
        path.stat().st_size
        for path in VIDEO_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def save_report(report):
    with REPORT_FILE.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=REPORT_COLUMNS
        )
        writer.writeheader()
        writer.writerows(report)


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

with MANIFEST_FILE.open("r", encoding="utf-8") as file:
    manifest = json.load(file)

if not isinstance(manifest, list):
    raise ValueError("Expected download_manifest.json to contain a list.")

if args.limit < 0:
    raise ValueError("--limit cannot be negative.")

if args.limit:
    selected_videos = manifest[:args.limit]
else:
    selected_videos = manifest


# Preserve the previous report once.
if REPORT_FILE.exists() and not OLD_REPORT_FILE.exists():
    shutil.copy2(REPORT_FILE, OLD_REPORT_FILE)


print("=" * 65)
print("MS-ASL VIDEO DOWNLOADER")
print("=" * 65)
print("Total unique videos:", len(manifest))
print("Videos in this run:", len(selected_videos))
print("Resolution limit: 480p")
print("JavaScript runtime: Node.js")
print("Destination:", VIDEO_DIR)
print(f"Storage limit: {MAX_STORAGE_GB} GB")
print()


# --------------------------------------------------
# DOWNLOAD
# --------------------------------------------------

report = []

options = {
    # Prefer combined MP4, then other combined formats.
    # Never require FFmpeg to merge separate streams.
    "format": (
        "best[height<=480][ext=mp4][vcodec!=none][acodec!=none]"
        "/best[height<=480][vcodec!=none][acodec!=none]"
        "/best[height<=?480][vcodec!=none][acodec!=none]"
    ),

    "js_runtimes": {
        "node": {}
    },

    "outtmpl": str(VIDEO_DIR / "%(id)s.%(ext)s"),

    "noplaylist": True,
    "overwrites": False,
    "continuedl": True,

    "retries": 2,
    "fragment_retries": 2,
    "extractor_retries": 2,
    "socket_timeout": 30,

    "quiet": False,
    "no_warnings": False,
    "ignoreerrors": False,
}

for index, item in enumerate(selected_videos, start=1):

    video_id = item["video_id"]
    url = f"https://www.youtube.com/watch?v={video_id}"

    print("\n" + "-" * 65)
    print(f"[{index}/{len(selected_videos)}] {video_id}")

    existing_file = get_video_file(video_id)

    if existing_file:
        print("Already downloaded:", existing_file.name)

        report.append({
            "video_id": video_id,
            "status": "already_exists",
            "file": str(existing_file),
            "error": ""
        })

        save_report(report)
        continue

    current_gb = get_storage_bytes() / (1024 ** 3)

    if current_gb >= MAX_STORAGE_GB:
        print("Storage limit reached. Stopping.")

        report.append({
            "video_id": video_id,
            "status": "not_attempted_storage_limit",
            "file": "",
            "error": "Storage limit reached."
        })

        save_report(report)
        break

    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            result = downloader.download([url])

        downloaded_file = get_video_file(video_id)

        if downloaded_file and downloaded_file.stat().st_size > 0:
            print("SUCCESS:", downloaded_file.name)

            report.append({
                "video_id": video_id,
                "status": "downloaded",
                "file": str(downloaded_file),
                "error": ""
            })

        else:
            report.append({
                "video_id": video_id,
                "status": "failed",
                "file": "",
                "error": f"No video file found. Return code: {result}"
            })

    except DownloadError as error:
        message = str(error)[:500]
        print("FAILED:", message)

        report.append({
            "video_id": video_id,
            "status": "failed",
            "file": "",
            "error": message
        })

    except Exception as error:
        message = str(error)[:500]
        print("UNEXPECTED ERROR:", message)

        report.append({
            "video_id": video_id,
            "status": "failed",
            "file": "",
            "error": message
        })

    # Save progress after every video.
    save_report(report)

    current_gb = get_storage_bytes() / (1024 ** 3)
    print(f"Current video storage: {current_gb:.3f} GB")


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

downloaded_count = sum(
    row["status"] == "downloaded" for row in report
)

existing_count = sum(
    row["status"] == "already_exists" for row in report
)

failed_count = sum(
    row["status"] == "failed" for row in report
)

total_size = get_storage_bytes()

print("\n" + "=" * 65)
print("DOWNLOAD SUMMARY")
print("=" * 65)

print("New downloads:", downloaded_count)
print("Already present:", existing_count)
print("Failed:", failed_count)
print("Processed:", len(report))
print(f"Video storage: {total_size / (1024 ** 3):.3f} GB")
print("Report:", REPORT_FILE)

print("\nDownload run completed.")
