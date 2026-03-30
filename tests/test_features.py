"""
test_features.py

Purpose:
Run a structured test of feature selection and feature matrix creation.
"""

from sklearn import datasets

from src.preprocess import load_and_split_data
from src.features import get_dataset_summary, get_sample_rows
from utils.run_tests import capture_output, log_test_output


def run_test() -> None:
    """
    Run a feature-preparation sniff test.

    This validates:
    - dataset summary creation
    - feature name collection
    - flower name collection
    - sample row extraction
    - train/test data availability from preprocessing
    """
    iris = datasets.load_iris()
    x = iris.data
    y = iris.target
    feature_names = iris.feature_names

    x_train, x_test, y_train, y_test, flower_names = load_and_split_data()

    summary = get_dataset_summary(x, feature_names, flower_names)
    sample_rows = get_sample_rows(x, y, flower_names)

    print("Feature Preparation Sniff Test")

    print("\nDataset Summary:")
    print(summary)

    print("\nFeature Names:")
    for feature_name in summary["feature_names"]:
        print(f"- {feature_name}")

    print("\nFlower Names:")
    for flower_name in summary["flower_names"]:
        print(f"- {flower_name.capitalize()}")

    print("\nSample Rows:")
    for row in sample_rows:
        print(row)

    print("\nSample Row Count:")
    print(len(sample_rows))

    print("\nFirst Sample Row Keys:")
    print(list(sample_rows[0].keys()))

    print("\nTrain/Test Split Check:")
    print(f"x_train shape: {x_train.shape}")
    print(f"x_test shape: {x_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

    print("\nBasic Consistency Checks:")
    print(f"Summary sample count matches dataset: {summary['num_samples'] == len(x)}")
    print(f"Summary feature count matches dataset: {summary['num_features'] == x.shape[1]}")
    print(f"Sample rows default to 5: {len(sample_rows) == 5}")
    print(f"Train and test rows total 150: {len(x_train) + len(x_test) == len(x)}")


if __name__ == "__main__":
    output = capture_output(run_test)
    print(output)
    log_test_output("python -m tests.test_features", output)
