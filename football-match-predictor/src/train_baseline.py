
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    f1_score
)


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/match_features.csv"

MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. SELECT FEATURES AND TARGET
# ==================================================

FEATURES = [

    # Home team statistics
    "home_win_rate",
    "home_points_per_game",
    "home_avg_goals_for",
    "home_avg_goals_against",
    "home_avg_goal_difference",

    # Away team statistics
    "away_win_rate",
    "away_points_per_game",
    "away_avg_goals_for",
    "away_avg_goals_against",
    "away_avg_goal_difference",

    # Relative performance
    "win_rate_difference",
    "points_per_game_difference",
    "avg_goals_for_difference",
    "avg_goals_against_difference",
    "avg_goal_difference_difference"
]

TARGET = "result"

CLASS_ORDER = ["Home Win", "Draw", "Away Win"]


# ==================================================
# 3. LOAD AND SORT DATA
# ==================================================

df = pd.read_csv(DATA_FILE)

df["match_date"] = pd.to_datetime(df["match_date"])

df = df.sort_values(
    ["match_date", "match_id"]
).reset_index(drop=True)

print("=" * 60)
print("BASELINE MODEL TRAINING")
print("=" * 60)

print("Total samples:", len(df))
print("Number of features:", len(FEATURES))


# ==================================================
# 4. VALIDATE INPUT DATA
# ==================================================

required_columns = FEATURES + [TARGET, "match_date"]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[FEATURES].isna().any().any():
    print("Warning: Missing feature values detected.")

if df[TARGET].isna().any():
    raise ValueError("Target contains missing values.")

if set(df[TARGET].unique()) != set(CLASS_ORDER):
    raise ValueError("Expected all three outcome classes.")


# ==================================================
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==================================================

unique_dates = np.sort(df["match_date"].unique())

split_index = int(len(unique_dates) * 0.8)

test_start_date = pd.Timestamp(
    unique_dates[split_index]
)

train_mask = df["match_date"] < test_start_date

test_mask = df["match_date"] >= test_start_date

X = df[FEATURES]
y = df[TARGET]

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

if set(y_train.unique()) != set(CLASS_ORDER):
    raise ValueError("Training set does not contain every class.")

if set(y_test.unique()) != set(CLASS_ORDER):
    raise ValueError("Test set does not contain every class.")

print("\nTRAIN-TEST SPLIT")
print("-" * 40)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training ends:", df.loc[train_mask, "match_date"].max())
print("Testing starts:", df.loc[test_mask, "match_date"].min())


# ==================================================
# 6. DEFINE MODELS
# ==================================================

models = {

    "Dummy Classifier": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DummyClassifier(strategy="prior"))
    ]),

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            C=1.0,
            random_state=42
        ))
    ])
}


# ==================================================
# 7. TRAIN AND EVALUATE
# ==================================================

results = []

for name, model in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", name)
    print("=" * 60)

    # Train the model.
    model.fit(X_train, y_train)

    # Predict class labels.
    predictions = model.predict(X_test)

    # Predict probabilities.
    probabilities = model.predict_proba(X_test)

    # Actual class order used by the model.
    classes = model.named_steps["classifier"].classes_

    # Classification metrics.
    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    loss = log_loss(
        y_test,
        probabilities,
        labels=classes
    )

    # Multiclass Brier score.
    actual_one_hot = np.column_stack([
        (y_test.to_numpy() == label).astype(int)
        for label in classes
    ])

    brier_score = np.mean(
        np.sum(
            (probabilities - actual_one_hot) ** 2,
            axis=1
        )
    )

    print("\nEvaluation Metrics")

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1-score:    {macro_f1:.4f}")
    print(f"Log Loss:          {loss:.4f}")
    print(f"Brier Score:       {brier_score:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_ORDER,
            zero_division=0
        )
    )

    # Confusion matrix.
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_ORDER
    )

    print("Confusion Matrix:")
    print(
        pd.DataFrame(
            cm,
            index=CLASS_ORDER,
            columns=CLASS_ORDER
        )
    )

    # Store performance.
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro F1": macro_f1,
        "Log Loss": loss,
        "Brier Score": brier_score
    })

    # Save prediction probabilities.
    prediction_df = df.loc[test_mask, [
        "match_date",
        "competition",
        "home_team",
        "away_team",
        "result"
    ]].copy()

    prediction_df["predicted_result"] = predictions

    for i, label in enumerate(classes):

        column = "prob_" + label.lower().replace(" ", "_")

        prediction_df[column] = probabilities[:, i]

    filename = name.lower().replace(" ", "_")

    prediction_df.to_csv(
        OUTPUT_DIR / f"{filename}_predictions.csv",
        index=False
    )

    # Save the trained model.
    joblib.dump(
        model,
        MODEL_DIR / f"{filename}.joblib"
    )


# ==================================================
# 8. COMPARE MODELS
# ==================================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "baseline_comparison.csv",
    index=False
)

print("\nModels and predictions saved successfully!")
