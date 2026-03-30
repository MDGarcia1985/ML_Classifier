"""
test_preprocess.py

Purpose:
Run a structured test of the preprocessing pipeline and log the results.

This test currently acts as a development-stage validation script,
not a formal unit test suite.
"""

from sklearn import datasets

from src.preprocess import load_and_split_data

from utils.run_tests import capture_output, log_test_output


def run_test() -> None:
    """
    Run a preprocessing pipeline sniff test.

    This validates:
    - iris dataset loading
    - feature matrix availability
    - label vector availability
    - flower name availability
    - training and testing split creation
    """
    iris = datasets.load_iris()
    x = iris.data
    y = iris.target
    x_train, x_test, y_train, y_test, flower_names = load_and_split_data()

    print("Preprocess Sniff Test")

    print("\nDataset Summary:")
    print(f"Total number of flowers in the dataset: {x.shape[0]}")
    print(f"Total number of features for each flower: {x.shape[1]}")
    print(f"Total number of labels: {len(y)}")
    print(f"Total number of flower types: {len(flower_names)}")

    print("\nFeature Names:")
    for each_feature in iris.feature_names:
        print(f"- {each_feature}")

    print("\nFlower Types:")
    for each_flower in flower_names:
        print(f"- {each_flower.capitalize()}")

    print("\nFirst 5 Rows of Feature Data:")
    for i in range(5):
        print(f"Flower #{i + 1}:")
        print(f"  Sepal Length: {x[i, 0]}")
        print(f"  Sepal Width: {x[i, 1]}")
        print(f"  Petal Length: {x[i, 2]}")
        print(f"  Petal Width: {x[i, 3]}")
        print(f"  Flower type: {y[i]}")
        print(f"  This flower is a: {flower_names[y[i]].capitalize()}")

    print("\nTrain/Test Split Summary:")
    print(f"Number of flowers in the training set: {len(x_train)}")
    print(f"Number of flowers in the testing set: {len(x_test)}")
    print(f"Number of labels in the training set: {len(y_train)}")
    print(f"Number of labels in the testing set: {len(y_test)}")

    print("\nShape Validation:")
    print(f"x_train shape: {x_train.shape}")
    print(f"x_test shape: {x_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

    print("\nBasic Consistency Checks:")
    print(f"Feature rows match label rows: {len(x) == len(y)}")
    print(f"Training rows match training labels: {len(x_train) == len(y_train)}")
    print(f"Testing rows match testing labels: {len(x_test) == len(y_test)}")
    print(f"Training and testing rows total 150: {len(x_train) + len(x_test) == len(x)}")


if __name__ == "__main__":
    output = capture_output(run_test)
    print(output)
    log_test_output("python -m tests.test_preprocess", output)
