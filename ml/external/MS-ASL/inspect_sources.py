
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent

SPLITS = ["train", "val", "test"]
TARGETS = {"yes", "thank you"}

all_records = defaultdict(list)


def get_video_id(url):
    if not url:
        return None

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    return parse_qs(parsed.query).get("v", [None])[0]


for split in SPLITS:
    path = BASE_DIR / f"MSASL_{split}.json"

    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    for record in records:
        label = " ".join(
            record.get("clean_text", "").lower().replace("_", " ").split()
        )

        if label in TARGETS:
            video_id = get_video_id(record.get("url", ""))

            all_records[label].append({
                "split": split,
                "video_id": video_id,
                "url": record.get("url"),
                "signer_id": record.get("signer_id"),
                "start_time": record.get("start_time"),
                "end_time": record.get("end_time"),
                "file": record.get("file")
            })


print("=" * 65)
print("UNIQUE VIDEO AND SIGNER ANALYSIS")
print("=" * 65)

for label in sorted(TARGETS):
    records = all_records[label]

    unique_videos = {
        r["video_id"] for r in records if r["video_id"]
    }

    unique_signers = {
        r["signer_id"] for r in records if r["signer_id"] is not None
    }

    print(f"\nSIGN: {label.upper()}")
    print("Annotation records:", len(records))
    print("Unique YouTube videos:", len(unique_videos))
    print("Unique signers:", len(unique_signers))
    print("Missing video IDs:", sum(r["video_id"] is None for r in records))

    print("\nSamples by split:")
    for split in SPLITS:
        subset = [r for r in records if r["split"] == split]
        print(f"  {split}: {len(subset)} annotations")

    print("\nUnique signer IDs:")
    print(sorted(unique_signers))


print("\n" + "=" * 65)
print("VIDEO OVERLAP BETWEEN SIGNS")
print("=" * 65)

yes_videos = {
    r["video_id"] for r in all_records["yes"] if r["video_id"]
}

thanks_videos = {
    r["video_id"] for r in all_records["thank you"] if r["video_id"]
}

shared = yes_videos.intersection(thanks_videos)

print("Videos containing both signs:", len(shared))
print("Shared video IDs:", sorted(shared))


print("\n" + "=" * 65)
print("VIDEO OVERLAP BETWEEN DATASET SPLITS")
print("=" * 65)

for label in sorted(TARGETS):
    print(f"\n{label.upper()}")

    split_videos = {}

    for split in SPLITS:
        split_videos[split] = {
            r["video_id"]
            for r in all_records[label]
            if r["split"] == split and r["video_id"]
        }

    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            overlap = split_videos[first] & split_videos[second]
            print(f"{first} vs {second}: {len(overlap)} shared videos")
print("\n" + "=" * 65)
print("CROSS-SIGN VIDEO OVERLAP BETWEEN SPLITS")
print("=" * 65)

split_videos = {}

for split in SPLITS:
    split_videos[split] = {
        r["video_id"]
        for label in TARGETS
        for r in all_records[label]
        if r["split"] == split and r["video_id"]
    }

for i, first in enumerate(SPLITS):
    for second in SPLITS[i + 1:]:
        overlap = split_videos[first] & split_videos[second]

        print(f"\n{first} vs {second}: {len(overlap)} shared videos")

        if overlap:
            for video_id in sorted(overlap):
                print(" ", video_id)