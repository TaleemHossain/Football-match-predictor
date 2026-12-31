
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MATCH_FILES = [
    ROOT / "data/raw/matches/la_liga/27.json",
    ROOT / "data/raw/matches/premier_league/27.json",
    ROOT / "data/raw/matches/serie_a/27.json"
]

EVENT_DIR = ROOT / "data/raw/events"

OUTPUT_DIR = ROOT / "data/processed"

OUTPUT_FILE = OUTPUT_DIR / "event_match_stats.csv"

SAMPLE_MATCH_ID = "3754010"


# ==================================================
# 2. INITIALIZE TEAM STATISTICS
# ==================================================

def create_empty_stats():

    return {
        "shots": 0,
        "shots_on_target": 0,
        "xg": 0.0,
        "xg_missing_shots": 0,

        "passes_attempted": 0,
        "passes_completed": 0,

        "pressures": 0,
        "interceptions": 0,
        "ball_recoveries": 0,
        "clearances": 0,
        "blocks": 0,
        "tackles": 0,

        "dribbles": 0,
        "carries": 0,

        "starting_formation": None,
        "tactical_shifts": 0
    }


# ==================================================
# 3. LOAD MATCH METADATA
# ==================================================

def load_matches():

    matches = []

    for file_path in MATCH_FILES:

        print(f"Loading match records: {file_path.name}")

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with file_path.open("r", encoding="utf-8") as f:
            records = json.load(f)

        for match in records:

            home = match["home_team"]
            away = match["away_team"]

            matches.append({

                "match_id": str(match["match_id"]),

                "competition_id": match["competition"]["competition_id"],

                "competition": match["competition"]["competition_name"],

                "season": match["season"]["season_name"],

                "match_date": match["match_date"],

                "home_team_id": home["home_team_id"],
                "home_team": home["home_team_name"],

                "away_team_id": away["away_team_id"],
                "away_team": away["away_team_name"],

                "home_score": match["home_score"],
                "away_score": match["away_score"]
            })

    df = pd.DataFrame(matches)

    if df["match_id"].duplicated().any():
        raise ValueError("Duplicate match IDs detected.")

    return df


# ==================================================
# 4. EXTRACT STATISTICS FROM ONE MATCH
# ==================================================

def extract_match_stats(match):

    match_id = match["match_id"]

    event_file = EVENT_DIR / f"{match_id}.json"

    if not event_file.exists():
        raise FileNotFoundError(
            f"Event file missing: {event_file}"
        )

    with event_file.open("r", encoding="utf-8") as f:
        events = json.load(f)

    if not isinstance(events, list) or not events:
        raise ValueError(
            f"Invalid or empty event file: {match_id}"
        )

    # Identify both teams using their unique IDs.
    teams = {
        match["home_team_id"]: {
            "team": match["home_team"],
            "opponent": match["away_team"],
            "side": "home"
        },

        match["away_team_id"]: {
            "team": match["away_team"],
            "opponent": match["home_team"],
            "side": "away"
        }
    }

    # Every team starts with zero accumulated statistics.
    stats = {
        team_id: create_empty_stats()
        for team_id in teams
    }

    # Keep track of shot outcome categories for validation.
    shot_outcomes = Counter()

    unassigned_events = 0

    # --------------------------------------------------
    # Process every event in the match.
    # --------------------------------------------------

    for event in events:

        event_type = (
            event.get("type", {}).get("name")
        )

        # Some events have no team associated with them.
        team_info = event.get("team") or {}

        team_id = team_info.get("id")

        # Ignore events that cannot be assigned
        # to either participating team.
        if team_id not in stats:
            unassigned_events += 1
            continue

        team_stats = stats[team_id]

        # ==============================================
        # SHOTS
        # ==============================================

        if event_type == "Shot":

            team_stats["shots"] += 1

            shot_data = event.get("shot") or {}

            xg = shot_data.get("statsbomb_xg")

            if isinstance(xg, (int, float)) and np.isfinite(xg):

                team_stats["xg"] += float(xg)

            else:

                team_stats["xg_missing_shots"] += 1

            outcome = (
                shot_data.get("outcome") or {}
            ).get("name", "Unknown")

            normalized_outcome = outcome.strip().lower()

            shot_outcomes[outcome] += 1

            # Goals, saved shots and saved-to-post
            # shots are treated as on target.
            if normalized_outcome in {
                "goal",
                "saved",
                "saved to post"
            }:

                team_stats["shots_on_target"] += 1


        # ==============================================
        # PASSES
        # ==============================================

        elif event_type == "Pass":

            team_stats["passes_attempted"] += 1

            pass_data = event.get("pass") or {}

            # StatsBomb convention:
            # Missing pass outcome indicates completion.
            if pass_data.get("outcome") is None:

                team_stats["passes_completed"] += 1


        # ==============================================
        # DEFENSIVE AND OTHER EVENTS
        # ==============================================

        elif event_type == "Pressure":

            team_stats["pressures"] += 1


        elif event_type == "Interception":

            team_stats["interceptions"] += 1


        elif event_type == "Ball Recovery":

            team_stats["ball_recoveries"] += 1


        elif event_type == "Clearance":

            team_stats["clearances"] += 1


        elif event_type == "Block":

            team_stats["blocks"] += 1


        # ==============================================
        # TACKLES
        # ==============================================

        elif event_type == "Duel":

            duel_data = event.get("duel") or {}

            duel_type = (
                duel_data.get("type") or {}
            ).get("name")

            if duel_type == "Tackle":

                team_stats["tackles"] += 1


        # ==============================================
        # DRIBBLES AND CARRIES
        # ==============================================

        elif event_type == "Dribble":

            team_stats["dribbles"] += 1


        elif event_type == "Carry":

            team_stats["carries"] += 1


        # ==============================================
        # STARTING FORMATION
        # ==============================================

        elif event_type == "Starting XI":

            tactics = event.get("tactics") or {}

            formation = tactics.get("formation")

            # Keep the first recorded starting formation.
            if (
                formation is not None
                and team_stats["starting_formation"] is None
            ):

                team_stats["starting_formation"] = str(formation)


        # ==============================================
        # TACTICAL CHANGES
        # ==============================================

        elif event_type == "Tactical Shift":

            team_stats["tactical_shifts"] += 1


    # ==================================================
    # 5. CREATE TWO TEAM-LEVEL RECORDS
    # ==================================================

    rows = []

    for team_id, team_info in teams.items():

        team_stats = stats[team_id]

        passes_attempted = team_stats["passes_attempted"]

        passes_completed = team_stats["passes_completed"]

        # Calculate passing accuracy.
        if passes_attempted > 0:

            pass_accuracy = (
                passes_completed / passes_attempted
            )

        else:

            pass_accuracy = np.nan

        # Determine outcome from the team's perspective.
        if match["home_score"] == match["away_score"]:

            result = "Draw"

        elif team_info["side"] == "home":

            result = (
                "Win"
                if match["home_score"] > match["away_score"]
                else "Loss"
            )

        else:

            result = (
                "Win"
                if match["away_score"] > match["home_score"]
                else "Loss"
            )

        row = {

            "match_id": match_id,

            "competition": match["competition"],

            "match_date": match["match_date"],

            "team_id": team_id,

            "team": team_info["team"],

            "opponent": team_info["opponent"],

            "side": team_info["side"],

            "result": result,

            **team_stats,

            "pass_accuracy": pass_accuracy,

            "unassigned_events": unassigned_events
        }

        rows.append(row)

    return rows, shot_outcomes


# ==================================================
# 6. PROCESS ALL MATCHES
# ==================================================

def main():

    print("=" * 65)
    print("EVENT DATA FEATURE EXTRACTION")
    print("=" * 65)

    matches = load_matches()

    print("\nTotal matches:", len(matches))

    all_rows = []

    all_shot_outcomes = Counter()

    for index, (_, match) in enumerate(
        matches.iterrows(), start=1
    ):

        rows, shot_outcomes = extract_match_stats(match)

        all_rows.extend(rows)

        all_shot_outcomes.update(shot_outcomes)

        if index % 100 == 0 or index == len(matches):

            print(
                f"Processed: {index}/{len(matches)} matches",
                flush=True
            )

    # ==================================================
    # 7. SAVE RESULTING DATASET
    # ==================================================

    dataset = pd.DataFrame(all_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset.to_csv(OUTPUT_FILE, index=False)

    # ==================================================
    # 8. VALIDATE THE DATASET
    # ==================================================

    print("\n" + "=" * 65)
    print("EVENT FEATURE EXTRACTION SUMMARY")
    print("=" * 65)

    print("Original matches:", len(matches))

    print("Generated team-match records:", len(dataset))

    print("Expected team-match records:", 2 * len(matches))

    print(
        "Unique match IDs:",
        dataset["match_id"].nunique()
    )

    print(
        "Missing team assignments:",
        dataset["team"].isna().sum()
    )

    print(
        "Missing xG values:",
        dataset["xg_missing_shots"].sum()
    )

    print(
        "Maximum unassigned events:",
        dataset["unassigned_events"].max()
    )

    print("\nShot outcome distribution:")

    print(all_shot_outcomes)

    # Each match must produce exactly two rows.
    records_per_match = dataset.groupby(
        "match_id"
    ).size()

    print(
        "\nMatches with exactly two team records:",
        (records_per_match == 2).sum()
    )

    # Check passing accuracy range.
    print("\nPass accuracy range:")

    print(
        dataset["pass_accuracy"].agg(["min", "max"])
    )

    # Inspect our previously examined sample match.
    sample = dataset[
        dataset["match_id"] == SAMPLE_MATCH_ID
    ]

    print("\nSAMPLE MATCH: NEWCASTLE VS WATFORD")

    display_columns = [
        "team",
        "shots",
        "shots_on_target",
        "xg",
        "passes_attempted",
        "passes_completed",
        "pass_accuracy",
        "pressures",
        "interceptions",
        "ball_recoveries",
        "clearances",
        "blocks",
        "tackles",
        "starting_formation"
    ]

    print(
        sample[display_columns]
        .round(3)
        .to_string(index=False)
    )

    # Final assertions.
    if len(dataset) != 2 * len(matches):

        raise ValueError(
            "Incorrect number of team-match records."
        )

    if not (records_per_match == 2).all():

        raise ValueError(
            "Some matches do not have exactly two team records."
        )

    if not dataset["pass_accuracy"].dropna().between(0, 1).all():

        raise ValueError(
            "Pass accuracy contains values outside 0-1."
        )

    print("\nEvent feature extraction completed!")

    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
