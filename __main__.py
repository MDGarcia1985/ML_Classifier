"""
__main__.py is the main execution point for the Iris flower classification demo.

It coordinates the full machine learning workflow:
1. Load and split the dataset
2. Summarize the dataset and inspect sample rows
3. Train the model
4. Make predictions
5. Evaluate prediction accuracy
6. Print detailed results
"""
from __future__ import annotations

from sklearn import datasets

from src import (
    load_and_split_data,
    get_dataset_summary,
    get_sample_rows,
    train_model,
    predict_model,
    evaluate_predictions,
    model_accuracy,
)


def main():
    iris = datasets.load_iris()
    x = iris.data
    y = iris.target
    feature_names = iris.feature_names

    x_train, x_test, y_train, y_test, flower_names = load_and_split_data()

    print("\n\n")
    print("=" * 50)
    print("IRIS DATASET - FLOWER CLASSIFICATION using Machine Learning")
    print("=" * 50)
    print("\n\n")

    summary = get_dataset_summary(x, feature_names, flower_names)

    print(f"\tTotal number of flowers in the dataset: {summary['num_samples']}")
    print(f"\tTotal number of features for each flower: {summary['num_features']}")

    print(f"\tThe 4 measurements (features) are:")
    for each_feature in summary["feature_names"]:
        print(f"\t\t- {each_feature}")

    print(f"\tThe 3 types of flowers (target classes) are:")
    for each_flower in summary["flower_names"]:
        print(f"\t\t- {each_flower.capitalize()}")

    print("\n\n")
    print(f"\t*** Here are the first 5 rows of the data: ***")
    print("=" * 50)

    sample_rows = get_sample_rows(x, y, flower_names, n=5)
    for row in sample_rows:
        print(f"\tFlower #{row['index']}: ")
        print(f"\t\tSepal Length: {row['sepal_length']}")
        print(f"\t\tSepal Width: {row['sepal_width']}")
        print(f"\t\tPetal Length: {row['petal_length']}")
        print(f"\t\tPetal Width: {row['petal_width']}")
        print(f"\t\tFlower type: {row['flower_type']}")
        print("\n")
        print(f"\t\tThis flower is a: {row['flower_name']}")
        print("\n")

    print("\t*** Splitting data into training and testing sets: ***")
    print(f"\t\tNumber of flowers in the training (study) set: {len(x_train)}")
    print(f"\t\tNumber of flowers in the testing set (quiz the model): {len(x_test)}")
    print("\n")

    model = train_model(x_train, y_train)

    print("\t*** The model has been created and trained: ***")
    print("\t*** The model has made its predictions on the testing data: ***")

    predictions = predict_model(model, x_test)
    accuracy = model_accuracy(predictions, y_test)
    detailed_results = evaluate_predictions(predictions, y_test, flower_names)

    num_correct = sum(predictions == y_test)
    num_total = len(y_test)

    print("\t*** Now we will evaluate the AI student model's performance using the testing data: ***")
    print(f"\t*** The model's accuracy on the testing data is: {accuracy * 100:.2f}% ***")
    print(f"\t*** Summary: {num_correct} correct out of {num_total} total predictions ***")

    print(f"\t*** Detailed Results by our AI student on the testing data: ***")
    print("=" * 50)
    for row in detailed_results:
        print(
            f"\t\tFlower {row['index']}: Predicted '{row['predicted']}' - "
            f"Actual '{row['actual']}' - Result: {row['result']}"
        )

    print("\n")
    print("=" * 50)
    print()


if __name__ == "__main__":
    main()