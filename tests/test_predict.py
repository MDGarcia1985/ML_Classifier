"""
test_predict.py

Purpose:
Run a structured test of prediction using the saved model artifact.
"""

from src.preprocess import load_and_split_data
from src.train import train_model
from src.predict import predict_model, evaluate_predictions, model_accuracy
from utils.run_tests import capture_output, log_test_output


def run_test() -> None:
    """
    Run a prediction sniff test using the trained model and test split.

    This validates:
    - prediction generation from the trained model
    - prediction evaluation formatting
    - accuracy calculation
    - result labeling against actual flower names
    """
    x_train, x_test, y_train, y_test, flower_names, feature_names = load_and_split_data()

    model = train_model(x_train, y_train)
    predictions = predict_model(model, x_test)
    results = evaluate_predictions(predictions, y_test, flower_names)
    accuracy = model_accuracy(predictions, y_test)

    print("Prediction Sniff Test")

    print("\nTrain/Test Shapes:")
    print(f"x_train: {x_train.shape}")
    print(f"x_test: {x_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")

    print("\nPredictions:")
    print(predictions)

    print("\nFirst 10 Evaluation Results:")
    for result in results[:10]:
        print(result)

    print("\nAccuracy:")
    print(accuracy)

    print("\nFlower Names:")
    for flower_name in flower_names:
        print(f"- {flower_name.capitalize()}")

    print("\nFeature Names:")
    for feature_name in feature_names:
        print(f"- {feature_name}")

    print("\nBasic Consistency Checks:")
    print(f"Prediction count matches test rows: {len(predictions) == len(y_test)}")
    print(f"Evaluation result count matches predictions: {len(results) == len(predictions)}")
    print(f"Accuracy is between 0 and 1: {0 <= accuracy <= 1}")


if __name__ == "__main__":
    output = capture_output(run_test)
    print(output)
    log_test_output("python -m tests.test_predict", output)
