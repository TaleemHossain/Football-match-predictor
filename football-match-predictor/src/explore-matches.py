import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path("data/raw/matches/la_liga")

total_matches = 0
total_scored = 0
total_outcomes = Counter()

print("\nLA LIGA DATASET SUMMARY")
print("-" * 85)

for file in sorted(DATA_DIR.glob("*.json")):

    with file.open("r", encoding="utf-8") as f:
        matches = json.load(f)

    scored_matches = [
        m for m in matches
        if m.get("home_score") is not None
        and m.get("away_score") is not None
    ]

    outcomes = Counter()

    for match in scored_matches:
        home = match["home_score"]
        away = match["away_score"]

        if home > away:
            outcomes["Home Win"] += 1
        elif home < away:
            outcomes["Away Win"] += 1
        else:
            outcomes["Draw"] += 1

    total_matches += len(matches)
    total_scored += len(scored_matches)
    total_outcomes.update(outcomes)

    season = matches[0]["season"]["season_name"] if matches else "Unknown"

    print(
        f"Season: {season:<12} | "
        f"Total: {len(matches):<5} | "
        f"Scored: {len(scored_matches):<5} | "
        f"Outcomes: {dict(outcomes)}"
    )

print("-" * 85)
print("TOTAL MATCH RECORDS:", total_matches)
print("COMPLETED MATCHES:", total_scored)
print("OVERALL OUTCOME DISTRIBUTION:", dict(total_outcomes))