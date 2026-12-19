
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------
# 1. Load pipeline dataset
# ---------------------------------------

df = pd.read_csv("data/pipeline_history.csv")

print("\n===== DATASET OVERVIEW =====")

print("\nFirst 5 records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn information:")
print(df.info())

# ---------------------------------------
# 2. Check missing values
# ---------------------------------------

print("\nMissing values:")
print(df.isnull().sum())

# ---------------------------------------
# 3. Pipeline success/failure analysis
# ---------------------------------------

print("\n===== PIPELINE RESULTS =====")

results = df["pipeline_failed"].value_counts()

print("Successful pipelines:", results.get(0, 0))
print("Failed pipelines:", results.get(1, 0))

print("\nFailure percentage:")
print(df["pipeline_failed"].mean() * 100)

# ---------------------------------------
# 4. Compare average feature values
# ---------------------------------------

print("\n===== FAILURE ANALYSIS =====")

analysis = df.groupby("pipeline_failed").mean(numeric_only=True)

print(analysis.T)

# ---------------------------------------
# 5. Dependency change analysis
# ---------------------------------------

print("\nFailure rate by dependency changes:")

dependency_analysis = df.groupby(
    "dependency_changes"
)["pipeline_failed"].mean() * 100

print(dependency_analysis)

# ---------------------------------------
# 6. Visualize pipeline outcomes
# ---------------------------------------

plt.figure(figsize=(7, 5))

results.plot(kind="bar")

plt.title("GitLab Pipeline Success vs Failure")
plt.xlabel("Pipeline Status (0=Success, 1=Failure)")
plt.ylabel("Number of Pipelines")

plt.tight_layout()
plt.savefig("data/pipeline_results.png")
plt.show()

# ---------------------------------------
# 7. Visualize failure correlation
# ---------------------------------------

correlation = df.drop(
    columns=["pipeline_id"]
).corr()

plt.figure(figsize=(11, 8))

plt.imshow(correlation, cmap="coolwarm", aspect="auto")

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Pipeline Feature Correlation")

plt.tight_layout()
plt.savefig("data/pipeline_correlation.png")
plt.show()

print("\nEDA completed successfully!")
