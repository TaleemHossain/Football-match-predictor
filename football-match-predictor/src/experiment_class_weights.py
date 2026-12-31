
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
    classification_report,
    confusion_matrix,
    log_loss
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
# 3. RECREATE THE OUTER TEST BOUNDARY
# ============================================

all_dates = np.sort(df["match_date"].unique())

outer_index = int(len(all_dates) * 0.8)

test_start = pd.Timestamp(all_dates[outer_index])

development_data = df[df["match_date"] < test_start].copy()

print("Development samples:", len(development_data))
print("Reserved final test start:", test_start)


# ============================================
# 4. TRAIN-VALIDATION SPLIT
# ============================================

development_dates = np.sort(
    development_data["match_date"].unique()
)

validation_index = int(len(development_dates) * 0.8)

validation_start = pd.Timestamp(
    development_dates[validation_index]
)

train_df = development_data[
    development_data["match_date"] < validation_start
].copy()

val_df = development_data[
    development_data["match_date"] >= validation_start
].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

print("\nTRAIN-VALIDATION SPLIT")
print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))

print("\nTraining distribution:")
print(y_train.value_counts())

print("\nValidation distribution:")
print(y_val.value_counts())


# ============================================
# 5. CALCULATE CLASS WEIGHTS
# ============================================

class_counts = y_train.value_counts()

n_samples = len(y_train)
n_classes = len(CLASS_ORDER)

class_weights = {
    label: n_samples / (n_classes * class_counts[label])
    for label in CLASS_ORDER
}

print("\nCALCULATED CLASS WEIGHTS")

for label, weight in class_weights.items():
    print(f"{label}: {weight:.4f}")


# ============================================
# 6. DEFINE MODELS
# ============================================

models = {

    "Unweighted Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            C=1.0
        ))
    ]),

    "Balanced Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            C=1.0,
            class_weight="balanced"
        ))
    ])
}


# ============================================
# 7. TRAIN AND EVALUATE
# ============================================

results = []

for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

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
        labels=CLASS_ORDER,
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

    print("\nMetrics")

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Log Loss:          {loss:.4f}")
    print(f"Brier Score:       {brier:.4f}")

    print("\nClassification Report")

    print(classification_report(
        y_val,
        predictions,
        labels=CLASS_ORDER,
        zero_division=0
    ))

    print("\nConfusion Matrix")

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
# 8. COMPARE EXPERIMENTS
# ============================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 60)
print("EXPERIMENT COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "class_weight_experiment.csv",
    index=False
)

print("\nValidation results saved successfully.")
