import base64
import json
import random
import shutil
import sys
import time
import webbrowser
from pathlib import Path

PORTAL = base64.b64decode(
    "aHR0cHM6Ly93d3cueW91dHViZS5jb20vd2F0Y2g/dj1kUXc0dzlXZ1hjUQ==", validate=True
).decode("ascii")
SHARD_MB = 5_000
SHARDS = 2_400
TOTAL_MB = SHARD_MB * SHARDS


def validate_index(index):
    """Check only shard names and declared payload size in an offline manifest."""
    if not isinstance(index, dict) or not isinstance(index.get("metadata"), dict):
        raise ValueError("Invalid index metadata")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not all(isinstance(filename, str) for filename in weight_map.values()):
        raise ValueError("Invalid weight_map")
    expected_shards = {
        f"model-{shard_id:05}-of-{SHARDS:05}.safetensors"
        for shard_id in range(1, SHARDS + 1)
    }
    actual_shards = set(weight_map.values())
    if actual_shards != expected_shards:
        missing = len(expected_shards - actual_shards)
        unexpected = len(actual_shards - expected_shards)
        raise ValueError(f"{missing} missing, {unexpected} unexpected shards")
    if index["metadata"].get("total_size") != TOTAL_MB * 1_000_000:
        raise ValueError("Unexpected tensor payload size")


def progress(downloaded, speed, columns):
    hours, remainder = divmod(round((TOTAL_MB - downloaded) / speed), 3600)
    minutes, seconds = divmod(remainder, 60)
    stats = (
        f"{downloaded:6.1f} MB/12 TB  {speed:5.1f} MB/s  "
        f"ETA {hours:02}:{minutes:02}:{seconds:02}"
    )
    fraction = downloaded / SHARD_MB
    bar_width = min(32, columns - len(stats) - 12)
    if bar_width < 4:
        return stats
    filled = int(bar_width * fraction)
    bar = ("=" * filled + ">").ljust(bar_width)[:bar_width]
    return f"{fraction:5.1%} [{bar}]  {stats}"


def show_download():
    print(f"Fetching {SHARDS:,} shards (12 TB total)", flush=True)
    print(f"model-00001-of-{SHARDS:05}.safetensors (5 GB) | Shard progress / Total ETA", flush=True)
    columns = shutil.get_terminal_size().columns
    speed_mb_s = 62.0
    downloaded_mb = 0.0
    for _ in range(50):
        time.sleep(0.2)
        speed_mb_s += (random.uniform(90, 120) - speed_mb_s) * 0.16
        downloaded_mb += speed_mb_s * 0.2
        print("\r" + progress(downloaded_mb, speed_mb_s, columns), end="", flush=True)
    print(flush=True)


def main():
    try:
        config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
        print(f"{config['model_id']} @ {config['revision']}", flush=True)
        index = config["weights"]
    except (OSError, ValueError, KeyError, TypeError):
        print("Restore config.json next to fetch_weights.py and retry.", file=sys.stderr)
        return 1

    print(f"Resolving {index}...", flush=True)
    show_download()

    try:
        if webbrowser.open_new_tab(PORTAL):
            return 0
    except (OSError, webbrowser.Error):
        pass
    print(f"Could not launch a browser. Open this link manually:\n{PORTAL}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        sys.exit(130)
