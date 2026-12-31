
import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict, deque, Counter


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

EVENT_FILE = ROOT / "data/processed/event_match_stats.csv"

BASE_FILE = ROOT / "data/processed/match_features.csv"

OUTPUT_DIR = ROOT / "data/processed"

EVENT_FEATURE_FILE = OUTPUT_DIR / "historical_event_features.csv"

COMBINED_FILE = OUTPUT_DIR / "match_features_with_events.csv"

WINDOW = 5


# Event metrics whose recent per-match averages we want.
COUNT_METRICS = [
    "shots",
    "shots_on_target",
    "xg",
    "passes_attempted",
    "pressures",
    "interceptions",
    "ball_recoveries",
    "clearances",
    "blocks",
    "tackles",
    "dribbles",
    "carries",
    "tactical_shifts"
]


# ==================================================
# 2. LOAD AND VALIDATE EVENT DATA
# ==================================================

def load_event_data():

    if not EVENT_FILE.exists():
        raise FileNotFoundError(EVENT_FILE)

    df = pd.read_csv(EVENT_FILE)

    df["match_id"] = df["match_id"].astype(str)

    df["match_date"] = pd.to_datetime(df["match_date"])

    print("Loaded event records:", len(df))

    if df["match_id"].nunique() != 1140:
        raise ValueError("Unexpected number of matches.")

    records_per_match = df.groupby("match_id").size()

    if not (records_per_match == 2).all():
        raise ValueError("Every match must have two team records.")

    if set(df["side"].unique()) != {"home", "away"}:
        raise ValueError("Unexpected home/away side values.")

    return df


# ==================================================
# 3. CALCULATE HISTORICAL STATISTICS
# ==================================================

def summarize_history(history):

    result = {}

    # ----------------------------------------------
    # A. Calculate recent averages of event metrics.
    # ----------------------------------------------

    for metric in COUNT_METRICS:

        values = [
            float(record[metric])
            for record in history
        ]

        result[f"{metric}_avg"] = np.mean(values)


    # ----------------------------------------------
    # B. Calculate pooled passing accuracy.
    # ----------------------------------------------

    total_passes = sum(
        record["passes_attempted"]
        for record in history
    )

    total_completed = sum(
        record["passes_completed"]
        for record in history
    )

    result["pass_accuracy"] = (
        total_completed / total_passes
        if total_passes > 0
        else np.nan
    )


    # ----------------------------------------------
    # C. Calculate shot-on-target rate.
    # ----------------------------------------------

    total_shots = sum(
        record["shots"]
        for record in history
    )

    total_shots_on_target = sum(
        record["shots_on_target"]
        for record in history
    )

    result["shot_on_target_rate"] = (
        total_shots_on_target / total_shots
        if total_shots > 0
        else np.nan
    )


    # ----------------------------------------------
    # D. Find the most frequently used formation.
    # ----------------------------------------------

    formations = [
        record["starting_formation"]
        for record in history
        if pd.notna(record["starting_formation"])
    ]

    if formations:

        counts = Counter(formations)

        highest_frequency = max(counts.values())

        # Resolve ties using the most recent formation.
        mode = next(
            formation
            for formation in reversed(formations)
            if counts[formation] == highest_frequency
        )

        result["formation_mode"] = str(mode)

    else:

        result["formation_mode"] = np.nan


    return result


# ==================================================
# 4. BUILD HISTORICAL FEATURES
# ==================================================

def build_features(event_df):

    # Each competition-team combination gets
    # an independent five-match history.
    histories = defaultdict(
        lambda: deque(maxlen=WINDOW)
    )

    feature_rows = []

    # Sort chronologically.
    event_df = event_df.sort_values(
        ["competition", "match_date", "match_id", "side"]
    )

    # Process one competition and one date at a time.
    daily_groups = event_df.groupby(
        ["competition", "match_date"],
        sort=True
    )

    for (competition, match_date), day_data in daily_groups:

        # Store current date's results separately.
        pending_updates = []

        # Process every individual match on this date.
        for match_id, match_data in day_data.groupby(
            "match_id",
            sort=False
        ):

            home_row = match_data[
                match_data["side"] == "home"
            ]

            away_row = match_data[
                match_data["side"] == "away"
            ]

            if len(home_row) != 1 or len(away_row) != 1:
                raise ValueError(
                    f"Invalid team records for {match_id}"
                )

            home_row = home_row.iloc[0]
            away_row = away_row.iloc[0]

            home_key = (competition, home_row["team_id"])
            away_key = (competition, away_row["team_id"])

            home_history = histories[home_key]
            away_history = histories[away_key]

            # We require five previous matches for
            # both teams before generating features.
            if (
                len(home_history) == WINDOW
                and len(away_history) == WINDOW
            ):

                home_stats = summarize_history(home_history)

                away_stats = summarize_history(away_history)

                features = {}

                # ----------------------------------
                # Home features
                # ----------------------------------

                for metric, value in home_stats.items():

                    features[f"home_recent_{metric}"] = value


                # ----------------------------------
                # Away features
                # ----------------------------------

                for metric, value in away_stats.items():

                    features[f"away_recent_{metric}"] = value


                # ----------------------------------
                # Relative numerical features
                # ----------------------------------

                for metric in COUNT_METRICS:

                    column = f"{metric}_avg"

                    features[f"{column}_difference"] = (
                        home_stats[column] - away_stats[column]
                    )


                # Additional ratios.
                for metric in [
                    "pass_accuracy",
                    "shot_on_target_rate"
                ]:

                    features[f"{metric}_difference"] = (
                        home_stats[metric] - away_stats[metric]
                    )


                # Formation is kept categorical.
                row = {
                    "match_id": str(match_id),
                    "competition": competition,
                    "match_date": match_date,
                    **features
                }

                feature_rows.append(row)


            # --------------------------------------
            # Queue history updates.
            # --------------------------------------

            home_record = home_row.to_dict()

            away_record = away_row.to_dict()

            pending_updates.append((
                home_key,
                home_record
            ))

            pending_updates.append((
                away_key,
                away_record
            ))


        # ------------------------------------------
        # Update only AFTER processing the entire date.
        # ------------------------------------------

        for team_key, record in pending_updates:

            histories[team_key].append(record)


    return pd.DataFrame(feature_rows)


# ==================================================
# 5. MERGE WITH ORIGINAL MATCH FEATURES
# ==================================================

def merge_datasets(event_features):

    base = pd.read_csv(BASE_FILE)

    base["match_id"] = base["match_id"].astype(str)

    base["match_date"] = pd.to_datetime(
        base["match_date"]
    )

    if base["match_id"].duplicated().any():
        raise ValueError("Duplicate IDs in base dataset.")

    if event_features["match_id"].duplicated().any():
        raise ValueError("Duplicate IDs in event features.")

    if set(base["match_id"]) != set(event_features["match_id"]):

        missing = (
            set(base["match_id"])
            - set(event_features["match_id"])
        )

        extra = (
            set(event_features["match_id"])
            - set(base["match_id"])
        )

        raise ValueError(
            f"Dataset mismatch. Missing: {len(missing)}, "
            f"Extra: {len(extra)}"
        )

    # Merge using the unique match identifier.
    combined = base.merge(
        event_features,
        on="match_id",
        how="inner",
        suffixes=("", "_event"),
        validate="one_to_one"
    )

    # Verify that both sources agree on key metadata.
    if not (
        combined["competition"]
        == combined["competition_event"]
    ).all():

        raise ValueError("Competition mismatch detected.")

    if not (
        pd.to_datetime(combined["match_date"])
        == pd.to_datetime(combined["match_date_event"])
    ).all():

        raise ValueError("Match date mismatch detected.")

    # Remove duplicate metadata columns.
    combined.drop(
        columns=["competition_event", "match_date_event"],
        inplace=True
    )

    combined.to_csv(COMBINED_FILE, index=False)

    return combined


# ==================================================
# 6. MAIN
# ==================================================

def main():

    print("=" * 65)
    print("ROLLING EVENT FEATURE ENGINEERING")
    print("=" * 65)

    event_df = load_event_data()

    print("\nGenerating historical event features...")

    event_features = build_features(event_df)

    if event_features.empty:
        raise ValueError("No historical event features generated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    event_features.to_csv(
        EVENT_FEATURE_FILE,
        index=False
    )

    print("\nEVENT FEATURE SUMMARY")
    print("-" * 65)

    print("Original team-match records:", len(event_df))

    print("Event-based match samples:", len(event_features))

    print("Unique matches:", event_features["match_id"].nunique())

    print("Event feature columns:", len(event_features.columns) - 3)

    print("\nHome formation distribution:")

    print(
        event_features["home_recent_formation_mode"]
        .value_counts()
        .head(10)
    )

    print("\nAway formation distribution:")

    print(
        event_features["away_recent_formation_mode"]
        .value_counts()
        .head(10)
    )

    print("\nMerging with original dataset...")

    combined = merge_datasets(event_features)

    print("\nFINAL COMBINED DATASET")
    print("-" * 65)

    print("Rows:", combined.shape[0])

    print("Columns:", combined.shape[1])

    print(
        "Missing values:",
        combined.isna().sum().sum()
    )

    print("\nSample numerical event features:")

    print(
        combined[[
            "home_recent_xg_avg",
            "away_recent_xg_avg",
            "home_recent_pass_accuracy",
            "away_recent_pass_accuracy",
            "home_recent_pressures_avg",
            "away_recent_pressures_avg"
        ]].head().round(3)
    )

    print("\nSaved event features:", EVENT_FEATURE_FILE)

    print("Saved combined dataset:", COMBINED_FILE)

    print("\nROLLING FEATURE ENGINEERING COMPLETED!")


if __name__ == "__main__":
    main()
