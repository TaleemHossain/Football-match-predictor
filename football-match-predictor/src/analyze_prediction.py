
import pandas as pd
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FILE = ROOT / "outputs/logistic_regression_predictions.csv"

df = pd.read_csv(FILE)

probability_columns = [
    "prob_home_win",
    "prob_draw",
    "prob_away_win"
]


# ========================================
# 1. HOW MANY TIMES DID THE MODEL
#    PREDICT EACH OUTCOME?
# ========================================

print("\n1. PREDICTED OUTCOME DISTRIBUTION")

print(df["predicted_result"].value_counts())


# ========================================
# 2. PREDICTED VS ACTUAL DISTRIBUTION
# ========================================

print("\n2. CONFUSION TABLE")

print(pd.crosstab(
    df["result"],
    df["predicted_result"],
    rownames=["Actual"],
    colnames=["Predicted"]
))


# ========================================
# 3. AVERAGE PREDICTED PROBABILITY
#    FOR EACH ACTUAL OUTCOME
# ========================================

print("\n3. MEAN PREDICTED PROBABILITIES")

print(
    df.groupby("result")[probability_columns]
    .mean()
    .round(3)
)


# ========================================
# 4. PROBABILITY DISTRIBUTION
#    FOR ACTUAL DRAW MATCHES
# ========================================

draw_matches = df[df["result"] == "Draw"]

print("\n4. ACTUAL DRAW MATCHES")

print(
    draw_matches[probability_columns]
    .describe()
    .round(3)
)


# ========================================
# 5. EXAMINE PREDICTIONS WITH
#    HIGH DRAW PROBABILITY
# ========================================

print("\n5. MATCHES WITH HIGHEST DRAW PROBABILITY")

print(
    df.sort_values(
        "prob_draw",
        ascending=False
    )[
        [
            "home_team",
            "away_team",
            "result",
            "predicted_result",
            *probability_columns
        ]
    ].head(10).to_string(index=False)
)


# ========================================
# 6. VERIFY PROBABILITIES
# ========================================

print("\n6. PROBABILITY VALIDATION")

probability_sums = df[probability_columns].sum(axis=1)

print(
    "Maximum probability sum error:",
    (probability_sums - 1).abs().max()
)

print(
    "Minimum probability:",
    df[probability_columns].min().min()
)

print(
    "Maximum probability:",
    df[probability_columns].max().max()
)


# ========================================
# 7. LEAGUE-WISE ACCURACY
# ========================================

print("\n7. LEAGUE-WISE ACCURACY")

df["correct"] = (
    df["result"] == df["predicted_result"]
)

print(
    df.groupby("competition")["correct"]
    .agg(["count", "mean"])
    .assign(
        accuracy=lambda x: x["mean"] * 100
    )
    .round(2)
)
