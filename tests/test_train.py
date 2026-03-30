"""
test_train.py

Purpose:
Run a structured test of the training pipeline.
"""

from src.preprocess import load_and_split_data
from src.train import train_model, test_model
from utils.run_tests import capture_output, log_test_output


def run_test() -> None:
    """
    Run a training pipeline sniff test.

    This validates:
    - train/test data loading from preprocessing
    - model training
    - prediction generation
    - accuracy calculation
    - prediction count reporting
    """
    x_train, x_test, y_train, y_test, flower_names, feature_names = load_and_split_data()

    model = train_model(x_train, y_train)
    predictions, acc, num_correct, num_total = test_model(model, x_test, y_test)

    print("Training Pipeline Sniff Test")

    print("\nTrain/Test Split:")
    print("x_train:", x_train.shape)
    print("x_test:", x_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    print("\nModel Details:")
    print(f"max_depth: {model.get_params()['max_depth']}")
    print(f"random_state: {model.get_params()['random_state']}")

    print("\nPredictions:")
    print(predictions)

    print("\nPrediction Names:")
    for prediction in predictions[:10]:
        print(f"- {flower_names[prediction].capitalize()}")

    print("\nAccuracy:")
    print(acc)

    print("\nPrediction Counts:")
    print(f"Number correct: {num_correct}")
    print(f"Number total: {num_total}")

    print("\nBasic Consistency Checks:")
    print(f"Prediction count matches test rows: {len(predictions) == len(y_test)}")
    print(f"Correct predictions do not exceed total: {num_correct <= num_total}")
    print(f"Accuracy is between 0 and 1: {0 <= acc <= 1}")


if __name__ == "__main__":
    output = capture_output(run_test)
    print(output)
    log_test_output("python -m tests.test_train", output)
