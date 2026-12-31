
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    log_loss,
    confusion_matrix
)


# ============================================
# 1. CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/match_features.csv"

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "result"

CLASS_ORDER = ["Home Win", "Draw", "Away Win"]


# ============================================
# 2. DEFINE ORIGINAL FEATURES
# ============================================

BASE_FEATURES = [

    "home_win_rate",
    "home_points_per_game",
    "home_avg_goals_for",
    "home_avg_goals_against",
    "home_avg_goal_difference",

    "away_win_rate",
    "away_points_per_game",
    "away_avg_goals_for",
    "away_avg_goals_against",
    "away_avg_goal_difference",

    "win_rate_difference",
    "points_per_game_difference",
    "avg_goals_for_difference",
    "avg_goals_against_difference",
    "avg_goal_difference_difference"
]


# ============================================
# 3. LOAD DATA
# ============================================

df = pd.read_csv(DATA_FILE)

df["match_date"] = pd.to_datetime(df["match_date"])

df = df.sort_values(
    ["match_date", "match_id"]
).reset_index(drop=True)


# ============================================
# 4. CREATE NEW SIMILARITY FEATURES
# ============================================

print("Creating similarity features...")

df["win_rate_gap"] = abs(
    df["home_win_rate"] - df["away_win_rate"]
)

df["points_per_game_gap"] = abs(
    df["home_points_per_game"] - df["away_points_per_game"]
)

df["goals_for_gap"] = abs(
    df["home_avg_goals_for"] - df["away_avg_goals_for"]
)

df["goals_against_gap"] = abs(
    df["home_avg_goals_against"] - df["away_avg_goals_against"]
)

df["goal_difference_gap"] = abs(
    df["home_avg_goal_difference"] - df["away_avg_goal_difference"]
)


SIMILARITY_FEATURES = [
    "win_rate_gap",
    "points_per_game_gap",
    "goals_for_gap",
    "goals_against_gap",
    "goal_difference_gap"
]

EXTENDED_FEATURES = BASE_FEATURES + SIMILARITY_FEATURES


# ============================================
# 5. TEMPORAL TRAIN-VALIDATION SPLIT
# ============================================

all_dates = np.sort(df["match_date"].unique())

# Preserve the original final test period.
outer_index = int(len(all_dates) * 0.8)

test_start = pd.Timestamp(all_dates[outer_index])

development = df[
    df["match_date"] < test_start
].copy()

# Split development data into training
# and validation sets using unique dates.
development_dates = np.sort(
    development["match_date"].unique()
)

validation_index = int(len(development_dates) * 0.8)

validation_start = pd.Timestamp(
    development_dates[validation_index]
)

train_df = development[
    development["match_date"] < validation_start
].copy()

val_df = development[
    development["match_date"] >= validation_start
].copy()

y_train = train_df[TARGET]
y_val = val_df[TARGET]

print("\nDATA SPLIT")
print("Training:", len(train_df))
print("Validation:", len(val_df))


# ============================================
# 6. CREATE FOUR EXPERIMENTS
# ============================================

experiments = {

    "Base - Unweighted": {
        "features": BASE_FEATURES,
        "class_weight": None
    },

    "Base - Balanced": {
        "features": BASE_FEATURES,
        "class_weight": "balanced"
    },

    "Similarity - Unweighted": {
        "features": EXTENDED_FEATURES,
        "class_weight": None
    },

    "Similarity - Balanced": {
        "features": EXTENDED_FEATURES,
        "class_weight": "balanced"
    }
}


# ============================================
# 7. TRAIN AND EVALUATE
# ============================================

results = []

for name, config in experiments.items():

    features = config["features"]
    weights = config["class_weight"]

    print("\n" + "=" * 65)
    print("EXPERIMENT:", name)
    print("=" * 65)

    X_train = train_df[features]
    X_val = val_df[features]

    model = Pipeline([

        ("imputer", SimpleImputer(strategy="median")),

        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            C=1.0,
            class_weight=weights
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)

    classes = model.named_steps["classifier"].classes_

    # Classification metrics.
    accuracy = accuracy_score(y_val, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_val, predictions
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    # Specifically investigate Draw prediction.
    draw_precision = precision_score(
        y_val,
        predictions,
        labels=["Draw"],
        average="macro",
        zero_division=0
    )

    draw_recall = recall_score(
        y_val,
        predictions,
        labels=["Draw"],
        average="macro",
        zero_division=0
    )

    # Probability metrics.
    loss = log_loss(
        y_val,
        probabilities,
        labels=classes
    )

    actual_one_hot = np.column_stack([
        (y_val.to_numpy() == label).astype(int)
        for label in classes
    ])

    brier = np.mean(
        np.sum(
            (probabilities - actual_one_hot) ** 2,
            axis=1
        )
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Balanced Accuracy:", round(balanced_accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("Draw Precision:", round(draw_precision, 4))
    print("Draw Recall:", round(draw_recall, 4))

    print("Log Loss:", round(loss, 4))
    print("Brier Score:", round(brier, 4))

    print("\nConfusion Matrix:")

    print(pd.DataFrame(
        confusion_matrix(
            y_val,
            predictions,
            labels=CLASS_ORDER
        ),
        index=CLASS_ORDER,
        columns=CLASS_ORDER
    ))

    results.append({
        "Experiment": name,
        "Features": len(features),
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro F1": macro_f1,
        "Draw Precision": draw_precision,
        "Draw Recall": draw_recall,
        "Log Loss": loss,
        "Brier Score": brier
    })


# ============================================
# 8. COMPARE ALL EXPERIMENTS
# ============================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 90)
print("FINAL EXPERIMENT COMPARISON")
print("=" * 90)

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "similarity_feature_experiment.csv",
    index=False
)

print("\nResults saved successfully!")
