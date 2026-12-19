
import numpy as np
import pandas as pd
from pathlib import Path

# ------------------------------------------------
# 1. Configuration
# ------------------------------------------------

np.random.seed(42)

TOTAL_PIPELINES = 500

# ------------------------------------------------
# 2. Generate pipeline features
# ------------------------------------------------

data = pd.DataFrame({
    "pipeline_id": range(1001, 1001 + TOTAL_PIPELINES),

    # Number of files changed in the commit
    "changed_files": np.random.randint(1, 40, TOTAL_PIPELINES),

    # Simulated code complexity (1 to 10)
    "code_complexity": np.random.randint(1, 11, TOTAL_PIPELINES),

    # Number of test cases executed
    "test_cases": np.random.randint(20, 300, TOTAL_PIPELINES),

    # Previous failures in recent pipeline history
    "previous_failures": np.random.randint(0, 8, TOTAL_PIPELINES),

    # Build execution duration in seconds
    "build_duration": np.random.randint(30, 400, TOTAL_PIPELINES),

    # Test execution duration in seconds
    "test_duration": np.random.randint(30, 600, TOTAL_PIPELINES),

    # Whether dependencies were modified
    "dependency_changes": np.random.randint(0, 2, TOTAL_PIPELINES),

    # Runner waiting time in seconds
    "runner_wait_time": np.random.randint(0, 120, TOTAL_PIPELINES),

    # Whether security configuration was modified
    "security_changes": np.random.randint(0, 2, TOTAL_PIPELINES)
})

# ------------------------------------------------
# 3. Create failure probability
# ------------------------------------------------

# Higher values for these features increase failure risk.
# These are simulated relationships, not learned yet.

risk_score = (
    -3.0
    + 0.035 * data["changed_files"]
    + 0.18 * data["code_complexity"]
    + 0.32 * data["previous_failures"]
    + 0.002 * data["build_duration"]
    + 0.002 * data["test_duration"]
    + 0.75 * data["dependency_changes"]
    + 0.008 * data["runner_wait_time"]
    + 0.65 * data["security_changes"]
)

# Convert risk score into a probability between 0 and 1
failure_probability = 1 / (1 + np.exp(-risk_score))

# ------------------------------------------------
# 4. Generate actual pipeline outcomes
# ------------------------------------------------

data["pipeline_failed"] = np.random.binomial(
    1,
    failure_probability
)

# ------------------------------------------------
# 5. Save dataset
# ------------------------------------------------

output_folder = Path("data")
output_folder.mkdir(exist_ok=True)

output_file = output_folder / "pipeline_history.csv"

data.to_csv(output_file, index=False)

# ------------------------------------------------
# 6. Display results
# ------------------------------------------------

print("\nDataset generated successfully!")

print(f"\nTotal pipelines: {len(data)}")

print("\nPipeline outcomes:")
print(data["pipeline_failed"].value_counts())

print("\nFailure distribution:")
print(data["pipeline_failed"].value_counts(normalize=True) * 100)

print("\nSample records:")
print(data.head(10))

print(f"\nSaved dataset to: {output_file}")
