
import json
from pathlib import Path
from collections import defaultdict, deque

import pandas as pd


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MATCH_FILES = {
    "La Liga": ROOT / "data/raw/matches/la_liga/27.json",
    "Premier League": ROOT / "data/raw/matches/premier_league/27.json",
    "Serie A": ROOT / "data/raw/matches/serie_a/27.json",
}

OUTPUT_DIR = ROOT / "data/processed"

WINDOW = 5


# ==================================================
# 2. LOAD MATCH DATA
# ==================================================

def load_matches():

    all_matches = []

    for league, file_path in MATCH_FILES.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing dataset: {file_path}"
            )

        print(f"Loading {league}...")

        with file_path.open("r", encoding="utf-8") as f:
            matches = json.load(f)

        for match in matches:

            home = match.get("home_team") or {}
            away = match.get("away_team") or {}

            home_score = match.get("home_score")
            away_score = match.get("away_score")

            if home_score is None or away_score is None:
                continue

            if not home.get("home_team_id") or not away.get("away_team_id"):
                continue

            record = {
                "match_id": match["match_id"],
                "competition_id": match["competition"]["competition_id"],
                "competition": league,
                "season": match["season"]["season_name"],

                "match_date": match["match_date"],
                "kick_off": match.get("kick_off"),

                "home_team_id": home["home_team_id"],
                "home_team": home["home_team_name"],

                "away_team_id": away["away_team_id"],
                "away_team": away["away_team_name"],

                "home_score": home_score,
                "away_score": away_score,
            }

            all_matches.append(record)

    df = pd.DataFrame(all_matches)

    if df.empty:
        raise ValueError("No completed matches were loaded.")

    if df["match_id"].duplicated().any():
        raise ValueError("Duplicate match IDs detected.")

    # Parse date and kickoff.
    kickoff = (
        df["kick_off"]
        .replace("", pd.NA)
        .fillna("12:00:00")
    )

    df["match_datetime"] = pd.to_datetime(
        df["match_date"].astype(str) + " " + kickoff.astype(str),
        errors="coerce"
    )

    if df["match_datetime"].isna().any():
        raise ValueError("Some match dates could not be parsed.")

    # Chronological ordering, separately within each competition.
    df = (
        df.sort_values(
            ["competition_id", "match_datetime", "match_id"]
        )
        .reset_index(drop=True)
    )

    print(f"\nTotal completed matches: {len(df)}")

    return df


# ==================================================
# 3. CALCULATE TEAM PERFORMANCE
# ==================================================

def calculate_team_stats(history):

    points = [record["points"] for record in history]

    goals_for = [record["goals_for"] for record in history]

    goals_against = [
        record["goals_against"] for record in history
    ]

    return {
        "matches": len(history),

        "win_rate": sum(p == 3 for p in points) / len(history),

        "points_per_game": sum(points) / len(history),

        "avg_goals_for": sum(goals_for) / len(history),

        "avg_goals_against": sum(goals_against) / len(history),

        "avg_goal_difference": sum(
            gf - ga for gf, ga in zip(goals_for, goals_against)
        ) / len(history)
    }


# ==================================================
# 4. BUILD FEATURES
# ==================================================


def build_features(matches):

    # Store the last five matches for every team.
    histories = defaultdict(lambda: deque(maxlen=WINDOW))

    dataset = []

    # Sort matches chronologically.
    matches = matches.sort_values(
        ["competition_id", "match_date", "match_id"]
    )

    # Process each competition and calendar date separately.
    daily_groups = matches.groupby(
        ["competition_id", "match_date"],
        sort=True
    )

    for (competition_id, match_date), day_matches in daily_groups:

        # Store updates temporarily.
        # No history is changed until the entire date is processed.
        pending_updates = []

        for _, match in day_matches.iterrows():

            home_key = (
                competition_id,
                match["home_team_id"]
            )

            away_key = (
                competition_id,
                match["away_team_id"]
            )

            home_history = histories[home_key]
            away_history = histories[away_key]

            # Generate features only when both teams have five previous matches.
            if (
                len(home_history) == WINDOW
                and len(away_history) == WINDOW
            ):

                home_stats = calculate_team_stats(home_history)
                away_stats = calculate_team_stats(away_history)

                features = {}

                # Home team features.
                for metric, value in home_stats.items():
                    features[f"home_{metric}"] = value

                # Away team features.
                for metric, value in away_stats.items():
                    features[f"away_{metric}"] = value

                # Difference between team performances.
                metrics = [
                    "win_rate",
                    "points_per_game",
                    "avg_goals_for",
                    "avg_goals_against",
                    "avg_goal_difference"
                ]

                for metric in metrics:
                    features[f"{metric}_difference"] = (
                        home_stats[metric] - away_stats[metric]
                    )

                # Determine actual match outcome.
                home_score = match["home_score"]
                away_score = match["away_score"]

                if home_score > away_score:
                    result = "Home Win"

                elif home_score < away_score:
                    result = "Away Win"

                else:
                    result = "Draw"

                # Construct one training sample.
                row = {
                    "match_id": match["match_id"],
                    "match_date": match["match_date"],
                    "competition": match["competition"],
                    "home_team": match["home_team"],
                    "away_team": match["away_team"],
                    "home_score": home_score,
                    "away_score": away_score,
                    **features,
                    "result": result
                }

                dataset.append(row)

            # Calculate points for updating future histories.
            home_score = match["home_score"]
            away_score = match["away_score"]

            if home_score > away_score:
                home_points, away_points = 3, 0

            elif home_score < away_score:
                home_points, away_points = 0, 3

            else:
                home_points, away_points = 1, 1

            # Queue the updates instead of applying immediately.
            pending_updates.append((
                home_key,
                {
                    "points": home_points,
                    "goals_for": home_score,
                    "goals_against": away_score
                }
            ))

            pending_updates.append((
                away_key,
                {
                    "points": away_points,
                    "goals_for": away_score,
                    "goals_against": home_score
                }
            ))

        # Update all histories AFTER processing the entire date.
        for team_key, record in pending_updates:
            histories[team_key].append(record)

    return pd.DataFrame(dataset)



# ==================================================
# 5. MAIN
# ==================================================

def main():

    print("=" * 55)
    print("FOOTBALL MATCH FEATURE ENGINEERING")
    print("=" * 55)

    matches = load_matches()

    print("\nBuilding rolling historical features...")

    dataset = build_features(matches)

    if dataset.empty:
        raise ValueError("No matches had sufficient history.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "match_features.csv"

    dataset.to_csv(output_path, index=False)

    print("\nFEATURE ENGINEERING COMPLETED")
    print("-" * 55)

    print("Original matches:", len(matches))
    print("Usable training samples:", len(dataset))

    print("\nOutcome distribution:")

    print(
        dataset["result"]
        .value_counts()
        .to_string()
    )

    print("\nOutcome percentages:")

    print(
        (dataset["result"].value_counts(normalize=True) * 100)
        .round(2)
        .to_string()
    )

    print("\nDataset shape:", dataset.shape)

    print("\nSample records:")

    print(
        dataset[
            ["competition", "home_team", "away_team", "result"]
        ].head(10).to_string(index=False)
    )

    print("\nSaved dataset:", output_path)


if __name__ == "__main__":
    main()
