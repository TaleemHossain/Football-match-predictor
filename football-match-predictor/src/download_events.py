
import json
import time
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


# ============================================
# 1. CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[1]

MATCH_FILES = [
    ROOT / "data/raw/matches/la_liga/27.json",
    ROOT / "data/raw/matches/premier_league/27.json",
    ROOT / "data/raw/matches/serie_a/27.json"
]

EVENT_DIR = ROOT / "data/raw/events"

BASE_URL = (
    "https://raw.githubusercontent.com/hudl/open-data/"
    "master/data/events/"
)

MAX_WORKERS = 10
MAX_RETRIES = 10


# ============================================
# 2. COLLECT MATCH IDS
# ============================================

def load_match_ids():

    match_ids = set()

    for file_path in MATCH_FILES:

        with file_path.open("r", encoding="utf-8") as f:
            matches = json.load(f)

        for match in matches:
            match_ids.add(str(match["match_id"]))

    return sorted(match_ids)


# ============================================
# 3. VALIDATE EXISTING FILES
# ============================================

def is_valid_json(path):

    try:

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        return isinstance(data, list)

    except (OSError, json.JSONDecodeError):
        return False


# ============================================
# 4. DOWNLOAD ONE MATCH
# ============================================

def download_event(match_id):

    EVENT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = EVENT_DIR / f"{match_id}.json"

    # Reuse previously downloaded valid files.
    if output_file.exists() and is_valid_json(output_file):
        return "cached", match_id, output_file.stat().st_size

    output_file.unlink(missing_ok=True)

    url = BASE_URL + f"{match_id}.json"

    for attempt in range(MAX_RETRIES):

        try:

            request = Request(
                url,
                headers={
                    "User-Agent": "Football-ML-Student-Project"
                }
            )

            with urlopen(request, timeout=120) as response:
                content = response.read()

            # Validate the downloaded JSON before saving.
            data = json.loads(content)

            if not isinstance(data, list):
                raise ValueError("Unexpected event JSON structure")

            if not data:
                raise ValueError("Event file is empty")

            # Save atomically to avoid incomplete files.
            temp_file = output_file.with_suffix(".json.part")

            temp_file.write_bytes(content)

            temp_file.replace(output_file)

            return "downloaded", match_id, len(content)

        except HTTPError as error:

            if error.code == 404:
                return "failed", match_id, "HTTP 404"

            message = f"HTTP {error.code}"

        except (URLError, TimeoutError, OSError,
                json.JSONDecodeError, ValueError) as error:

            message = str(error)

        if attempt < MAX_RETRIES - 1:

            delay = min(2 ** attempt, 20)

            time.sleep(delay)

    return "failed", match_id, message


# ============================================
# 5. DOWNLOAD ALL EVENT FILES
# ============================================

def main():

    print("=" * 60)
    print("STATSBOMB EVENT DATA DOWNLOADER")
    print("=" * 60)

    match_ids = load_match_ids()

    print("Total matches:", len(match_ids))
    print("Download directory:", EVENT_DIR)
    print("Parallel workers:", MAX_WORKERS)

    results = Counter()
    failures = []

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {
            executor.submit(download_event, mid): mid
            for mid in match_ids
        }

        for index, future in enumerate(
            as_completed(futures), start=1
        ):

            try:
                status, match_id, size = future.result()

                results[status] += 1

                if status == "failed":
                    failures.append((match_id, size))

            except Exception as error:

                results["failed"] += 1

                failures.append(
                    (futures[future], str(error))
                )

            if index % 25 == 0 or index == len(match_ids):

                print(
                    f"Progress: {index}/{len(match_ids)} "
                    f"| Downloaded: {results['downloaded']} "
                    f"| Cached: {results['cached']} "
                    f"| Failed: {results['failed']}",
                    flush=True
                )

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)

    print("Total matches:", len(match_ids))
    print("Newly downloaded:", results["downloaded"])
    print("Already cached:", results["cached"])
    print("Failed:", results["failed"])

    if failures:

        print("\nFailed match IDs:")

        for match_id, error in failures:
            print(match_id, error)

        raise SystemExit(
            "Some event files could not be downloaded."
        )

    total_size = sum(
        file.stat().st_size
        for file in EVENT_DIR.glob("*.json")
    )

    print(
        f"\nTotal event data size: "
        f"{total_size / (1024 ** 3):.2f} GB"
    )

    print("All event files downloaded and validated!")


if __name__ == "__main__":
    main()
