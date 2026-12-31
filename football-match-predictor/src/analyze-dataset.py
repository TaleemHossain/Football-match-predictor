import pandas as pd
import numpy as np
from pathlib import Path

# Load datasets
Root = Path(__file__).resolve().parents[1]

DATA_FILE = Root / "data/processed/match_features.csv"
df = pd.read_csv(DATA_FILE)
df["match_date"] = pd.to_datetime(df["match_date"])

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Basic DataSet information
print("\n1. Dataset Information:")
print("Shape: ", df.shape)

print("\nColumn Names: ")
print(df.columns.tolist())

print("\nData types: ")
print(df.dtypes)

print("\nFirst five records: ")
print(df.head())

# Check Missing Values
print("\n2. Missing Values")
missing = df.isnull().sum()

print(missing[missing > 0])

if(missing.sum() == 0):
    print("No Missing Values Found!!!")
else:
    print("Total Missing Values: ", missing.sum())
    
# Check Duplicate Matches
print("\n3. Duplicate Records")

duplicates = df["match_id"].duplicated().sum()
print("Duplicate match ids: ", duplicates)

# Check Historical Features
print("\n4. Historical Features")

feature_columns = [
    "home_matches",
    "home_win_rate",
    "home_points_per_game",
    "home_avg_goals_for",
    "home_avg_goals_against",
    "home_avg_goal_difference",
    
    "away_matches",
    "away_win_rate",
    "away_points_per_game",
    "away_avg_goals_for",
    "away_avg_goals_against",
    "away_avg_goal_difference",
    
    "win_rate_difference",
    "points_per_game_difference",
    "avg_goals_for_difference",
    "avg_goals_against_difference",
    "avg_goal_difference_difference",
]

print("\nHome History Length: ", df["home_matches"].value_counts().to_dict())
print("\nAway History Length: ", df["away_matches"].value_counts().to_dict())

print("\nPoints per Game Range: ")
print(df[["home_points_per_game", "away_points_per_game"]].agg(["min", "max"]))

win_diff_error = (df["win_rate_difference"] - (df["home_win_rate"] - df["away_win_rate"])).abs().max()

print("\nMaximum win-rate difference error: ", win_diff_error)

# Feature Statistics
print("\n5. Feature Descriptive Statistics")

print(df[feature_columns].describe().round(3))

# Outcome Distribution
print("\n6. Overall Outcome Distribution")

print(df["result"].value_counts())

print("\nOutcome Percentages: ")
print((df["result"].value_counts(normalize=True) * 100).round(2))

# League wise Outcome Distribution
print("\n7. League-wise Outcome Distribution")

league_counts = pd.crosstab(df["competition"], df["result"])
print(league_counts)

league_percentages = pd.crosstab(df["competition"], df["result"], normalize="index") * 100

print("\nPercentages: ", league_percentages.round(2))

# Check Chronological Order
print("\n8. Chronological Order")

for league, group in df.groupby("competition", sort=False):
    dates = pd.to_datetime(group["match_date"])
    print(league, "Chronologically Sorted: ", dates.is_monotonic_increasing)

# Final Statement

print("\n" + "=" * 60)
print("EDA COMPLETED")
print("=" * 60)