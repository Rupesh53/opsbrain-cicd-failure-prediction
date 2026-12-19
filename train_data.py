
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------------------
# 1. Load historical pipeline data
# -----------------------------------------

df = pd.read_csv("data/pipeline_history.csv")

print("Dataset loaded:", df.shape)

# -----------------------------------------
# 2. Separate features and target
# -----------------------------------------

# Features = Information used for prediction

X = df.drop(
    columns=["pipeline_id", "pipeline_failed"]
)

# Target = Actual pipeline outcome

y = df["pipeline_failed"]

print("\nFeatures:")
print(X.columns.tolist())

# -----------------------------------------
# 3. Split training and testing data
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# -----------------------------------------
# 4. Create Random Forest model
# -----------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    random_state=42,
    class_weight="balanced"
)

# -----------------------------------------
# 5. Train the model
# -----------------------------------------

print("\nTraining ML model...")

model.fit(X_train, y_train)

print("Model training completed!")

# -----------------------------------------
# 6. Predict test records
# -----------------------------------------

predictions = model.predict(X_test)

# Probability of failure (class 1)
failure_probabilities = model.predict_proba(X_test)[:, 1]

# -----------------------------------------
# 7. Evaluate model
# -----------------------------------------

print("\n===== MODEL EVALUATION =====")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions), 3)
)

print(
    "Precision:",
    round(precision_score(y_test, predictions, zero_division=0), 3)
)

print(
    "Recall:",
    round(recall_score(y_test, predictions, zero_division=0), 3)
)

print(
    "F1 Score:",
    round(f1_score(y_test, predictions, zero_division=0), 3)
)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# -----------------------------------------
# 8. Feature importance
# -----------------------------------------

importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance)

# -----------------------------------------
# 9. Save trained model
# -----------------------------------------

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/failure_model.pkl")

print("\nModel saved successfully!")
print("Location: models/failure_model.pkl")
