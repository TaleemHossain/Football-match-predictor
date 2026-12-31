
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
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

FEATURES = [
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

unique_dates = np.sort(df["match_date"].unique())

outer_index = int(len(unique_dates) * 0.8)

test_start = pd.Timestamp(unique_dates[outer_index])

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
]

val_df = development[
    development["match_date"] >= validation_start
]

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))


# ============================================
# 4. DEFINE MODELS
# ============================================

models = {

    "Logistic Regression": Pipeline([

        ("imputer", SimpleImputer(strategy="median")),

        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            C=1.0
        ))
    ]),

    "Random Forest": Pipeline([

        ("imputer", SimpleImputer(strategy="median")),

        ("classifier", RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ))
    ])
}


# ============================================
# 5. TRAIN AND EVALUATE
# ============================================

results = []

for name, model in models.items():

    print("\n" + "=" * 65)
    print("MODEL:", name)
    print("=" * 65)

    # Train using training data.
    model.fit(X_train, y_train)

    # Generate predictions.
    predictions = model.predict(X_val)

    # Generate probability distributions.
    probabilities = model.predict_proba(X_val)

    classifier = model.named_steps["classifier"]

    classes = classifier.classes_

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

    print("\nEvaluation Metrics")

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Draw Precision:    {draw_precision:.4f}")
    print(f"Draw Recall:       {draw_recall:.4f}")
    print(f"Log Loss:          {loss:.4f}")
    print(f"Brier Score:       {brier:.4f}")

    print("\nClassification Report")

    print(
        classification_report(
            y_val,
            predictions,
            labels=CLASS_ORDER,
            zero_division=0
        )
    )

    print("\nConfusion Matrix")

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=CLASS_ORDER
    )

    print(pd.DataFrame(
        cm,
        index=CLASS_ORDER,
        columns=CLASS_ORDER
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro F1": macro_f1,
        "Draw Precision": draw_precision,
        "Draw Recall": draw_recall,
        "Log Loss": loss,
        "Brier Score": brier
    })

    # Save predictions.
    prediction_df = val_df[
        [
            "match_date",
            "competition",
            "home_team",
            "away_team",
            "result"
        ]
    ].copy()

    prediction_df["predicted_result"] = predictions

    for i, label in enumerate(classes):

        column = "prob_" + label.lower().replace(" ", "_")

        prediction_df[column] = probabilities[:, i]

    filename = name.lower().replace(" ", "_")

    prediction_df.to_csv(
        OUTPUT_DIR / f"{filename}_validation.csv",
        index=False
    )

    # Save Random Forest feature importance.
    if name == "Random Forest":

        importance = pd.Series(
            classifier.feature_importances_,
            index=FEATURES
        ).sort_values(ascending=False)

        print("\nRandom Forest Feature Importance")

        print(importance.round(4))

        importance.to_csv(
            OUTPUT_DIR / "random_forest_importance.csv"
        )


# ============================================
# 6. FINAL COMPARISON
# ============================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 90)
print("LOGISTIC REGRESSION VS RANDOM FOREST")
print("=" * 90)

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "random_forest_comparison.csv",
    index=False
)

print("\nExperiment completed!")
