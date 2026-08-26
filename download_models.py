#!/usr/bin/env python3
"""Download the pretrained image-captioning weights from GitHub Releases.

The .h5 weight files exceed GitHub's 100 MB git limit, so they are attached to
the "model-weights" release of this repository instead. Run this once after
cloning:

    python download_models.py

Requires only the Python standard library.
"""
import argparse
import json
import os
import sys
import urllib.request

REPO = "ShreeSamal/Trailer-Generator"
RELEASE_TAG = "model-weights"
API_URL = f"https://api.github.com/repos/{REPO}/releases/tags/{RELEASE_TAG}"
HEADERS = {
    "User-Agent": "trailer-generator-download_models.py",
    "Accept": "application/vnd.github+json",
}


def human_size(num_bytes):
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} B"
        num_bytes /= 1024


def list_assets():
    req = urllib.request.Request(API_URL, headers=HEADERS)
    try:
        with urllib.request.urlopen(req) as resp:
            payload = json.load(resp)
    except Exception as exc:
        sys.exit(f"Could not query release '{RELEASE_TAG}' of {REPO}: {exc}")
    return payload.get("assets", [])


def download(asset, dest_dir, force=False):
    target = os.path.join(dest_dir, asset["name"])
    expected = asset["size"]

    if os.path.exists(target) and os.path.getsize(target) == expected and not force:
        print(f"  '{asset['name']}' already present ({human_size(expected)}), skipping.")
        return

    tmp_path = target + ".part"
    print(f"  Downloading {asset['name']} ({human_size(expected)})...")
    req = urllib.request.Request(asset["browser_download_url"], headers=HEADERS)
    received = 0
    last_pct = -1
    with urllib.request.urlopen(req) as resp, open(tmp_path, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            received += len(chunk)
            pct = int(received * 100 / expected) if expected else 100
            if pct != last_pct and pct % 5 == 0:
                print(f"\r  {pct}% ({human_size(received)} / {human_size(expected)})", end="")
                last_pct = pct
    print()

    if received != expected:
        sys.exit(f"Download incomplete for '{asset['name']}': got {received} bytes, expected {expected}.")
    os.replace(tmp_path, target)
    print(f"  Saved to {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="saved_models", help="Directory to place the weight files (default: saved_models)")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)

    print(f"Fetching model weights from github.com/{REPO} (release: {RELEASE_TAG})")
    assets = list_assets()
    if not assets:
        sys.exit("No downloadable assets were found on the release. Is it published?")
    for asset in assets:
        download(asset, args.dest, force=args.force)
    print("Done. Model weights are ready in:", args.dest)


if __name__ == "__main__":
    main()
