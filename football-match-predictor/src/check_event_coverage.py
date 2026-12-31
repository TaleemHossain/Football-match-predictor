
import json
import pandas as pd

from pathlib import Path
from urllib.request import Request, urlopen


# ============================================
# 1. CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[1]

MATCH_FILES = {
    "La Liga": ROOT / "data/raw/matches/la_liga/27.json",
    "Premier League": ROOT / "data/raw/matches/premier_league/27.json",
    "Serie A": ROOT / "data/raw/matches/serie_a/27.json"
}

OUTPUT_DIR = ROOT / "data/processed"

API_URL = (
    "https://api.github.com/repos/hudl/open-data/"
    "git/trees/master?recursive=1"
)


# ============================================
# 2. LOAD OUR MATCH IDS
# ============================================

print("Loading our 1,140 match records...")

matches = []

for competition, file_path in MATCH_FILES.items():

    with file_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    for match in records:

        matches.append({
            "match_id": str(match["match_id"]),
            "competition": competition,
            "match_date": match["match_date"],
            "home_team": match["home_team"]["home_team_name"],
            "away_team": match["away_team"]["away_team_name"]
        })

matches_df = pd.DataFrame(matches)

if matches_df["match_id"].duplicated().any():
    raise ValueError("Duplicate match IDs found!")


# ============================================
# 3. FETCH REPOSITORY FILE METADATA
# ============================================

print("\nFetching GitHub repository file tree...")

request = Request(
    API_URL,
    headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "Football-Match-Prediction-Project"
    }
)

with urlopen(request, timeout=120) as response:
    repository_data = json.load(response)

# GitHub may truncate very large recursive trees.
if repository_data.get("truncated"):
    raise RuntimeError(
        "GitHub returned an incomplete file tree. "
        "We need to use a different coverage method."
    )

tree = repository_data["tree"]

print("Repository entries retrieved:", len(tree))


# ============================================
# 4. IDENTIFY EVENT AND LINEUP FILES
# ============================================

available_paths = {
    item["path"]
    for item in tree
    if item["type"] == "blob"
}

event_paths = {
    path
    for path in available_paths
    if path.startswith("data/events/")
}

lineup_paths = {
    path
    for path in available_paths
    if path.startswith("data/lineups/")
}

print("Event files available:", len(event_paths))
print("Lineup files available:", len(lineup_paths))


# ============================================
# 5. CHECK EACH MATCH
# ============================================

matches_df["event_available"] = matches_df["match_id"].apply(
    lambda mid: f"data/events/{mid}.json" in event_paths
)

matches_df["lineup_available"] = matches_df["match_id"].apply(
    lambda mid: f"data/lineups/{mid}.json" in lineup_paths
)

matches_df["both_available"] = (
    matches_df["event_available"]
    & matches_df["lineup_available"]
)


# ============================================
# 6. OVERALL COVERAGE
# ============================================

print("\n" + "=" * 60)
print("OVERALL DATA COVERAGE")
print("=" * 60)

total = len(matches_df)

event_count = matches_df["event_available"].sum()

lineup_count = matches_df["lineup_available"].sum()

both_count = matches_df["both_available"].sum()

print("Total matches:", total)

print(
    f"Event data: {event_count} "
    f"({event_count / total * 100:.2f}%)"
)

print(
    f"Lineup data: {lineup_count} "
    f"({lineup_count / total * 100:.2f}%)"
)

print(
    f"Both available: {both_count} "
    f"({both_count / total * 100:.2f}%)"
)


# ============================================
# 7. LEAGUE-WISE COVERAGE
# ============================================

print("\nLEAGUE-WISE COVERAGE")

summary = matches_df.groupby("competition").agg(
    total_matches=("match_id", "count"),
    events_available=("event_available", "sum"),
    lineups_available=("lineup_available", "sum"),
    both_available=("both_available", "sum")
)

print(summary)


# ============================================
# 8. SAVE COVERAGE REPORT
# ============================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "event_coverage.csv"

matches_df.to_csv(output_file, index=False)

print("\nCoverage report saved to:", output_file)

print("\nCOVERAGE AUDIT COMPLETED")
