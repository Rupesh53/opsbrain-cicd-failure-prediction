
import pandas as pd
import joblib

# Load previously trained model
model = joblib.load("models/failure_model.pkl")

# Information about a new pipeline
new_pipeline = pd.DataFrame([{
    "changed_files": 25,
    "code_complexity": 8,
    "test_cases": 150,
    "previous_failures": 4,
    "build_duration": 250,
    "test_duration": 400,
    "dependency_changes": 1,
    "runner_wait_time": 30,
    "security_changes": 0
}])

# Predict pipeline outcome
prediction = model.predict(new_pipeline)[0]

# Get failure probability
probability = model.predict_proba(new_pipeline)[0][1]

print("\n===== CI/CD FAILURE PREDICTION =====")

print(f"Failure probability: {probability:.2%}")

if prediction == 1:
    print("Prediction: HIGHER FAILURE RISK")
    print("Recommendation: Review pipeline configuration.")
else:
    print("Prediction: LOWER FAILURE RISK")
    print("Recommendation: Proceed with normal checks.")
