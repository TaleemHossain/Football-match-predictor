
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

files = [
    ROOT / "data/raw/matches/la_liga/27.json",
    ROOT / "data/raw/matches/premier_league/27.json",
    ROOT / "data/raw/matches/serie_a/27.json"
]

total = 0

for path in files:

    if not path.exists():
        print(f"Missing file: {path}")
        continue

    with path.open("r", encoding="utf-8") as f:
        matches = json.load(f)

    completed = [
        m for m in matches
        if m.get("home_score") is not None
        and m.get("away_score") is not None
    ]

    unique_ids = len({
        m["match_id"] for m in matches
    })

    competition = (
        matches[0]["competition"]["competition_name"]
        if matches else "Unknown"
    )

    print(f"\nCompetition: {competition}")
    print(f"Total matches: {len(matches)}")
    print(f"Completed matches: {len(completed)}")
    print(f"Unique match IDs: {unique_ids}")

    total += len(completed)

print("\n" + "=" * 40)
print("TOTAL COMPLETED MATCHES:", total)