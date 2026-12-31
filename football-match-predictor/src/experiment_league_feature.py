
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    confusion_matrix,
    classification_report
)


# ============================================
# 1. CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/match_features.csv"

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = ["competition"]

TARGET = "result"

CLASS_ORDER = ["Home Win", "Draw", "Away Win"]


# ============================================
# 2. LOAD DATA
# ============================================

df = pd.read_csv(DATA_FILE)

df["match_date"] = pd.to_datetime(df["match_date"])

df = df.sort_values(
    ["match_date", "match_id"]
).reset_index(drop=True)


# ============================================
# 3. CHRONOLOGICAL SPLIT
# ============================================

dates = np.sort(df["match_date"].unique())

outer_index = int(len(dates) * 0.8)

test_start = pd.Timestamp(dates[outer_index])

development = df[
    df["match_date"] < test_start
].copy()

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


# ============================================
# 4. CREATE TWO INPUT CONFIGURATIONS
# ============================================

X_train_base = train_df[NUMERIC_FEATURES]
X_val_base = val_df[NUMERIC_FEATURES]

X_train_league = train_df[
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
]

X_val_league = val_df[
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
]


# ============================================
# 5. DEFINE NUMERICAL PREPROCESSING
# ============================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# ============================================
# 6. DEFINE LEAGUE-AWARE PREPROCESSING
# ============================================

preprocessor = ColumnTransformer([

    (
        "numeric",
        numeric_pipeline,
        NUMERIC_FEATURES
    ),

    (
        "categorical",
        OneHotEncoder(handle_unknown="ignore"),
        CATEGORICAL_FEATURES
    )

])


# ============================================
# 7. DEFINE MODELS
# ============================================

models = {

    "Logistic - Without League": Pipeline([
        ("preprocessing", numeric_pipeline),
        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            C=1.0
        ))
    ]),

    "Logistic - With League": Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            C=1.0
        ))
    ])

}


# ============================================
# 8. TRAIN AND EVALUATE
# ============================================

results = []

for name, model in models.items():

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    if "With League" in name:
        X_train = X_train_league
        X_val = X_val_league
    else:
        X_train = X_train_base
        X_val = X_val_base

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)

    classes = model.named_steps["classifier"].classes_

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
    print("Log Loss:", round(loss, 4))
    print("Brier Score:", round(brier, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_val,
        predictions,
        labels=CLASS_ORDER,
        zero_division=0
    ))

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
        "Model": name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro F1": macro_f1,
        "Log Loss": loss,
        "Brier Score": brier
    })


# ============================================
# 9. COMPARE EXPERIMENTS
# ============================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 75)
print("LEAGUE FEATURE EXPERIMENT")
print("=" * 75)

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "league_feature_experiment.csv",
    index=False
)

print("\nExperiment completed!")
