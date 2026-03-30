# Iris Flower Classification Demo

This project is a modular machine learning demo built around the Iris dataset from `scikit-learn`.

It starts from the classroom version in [archive/main_demo.py](ML_Classifier/archive/main_demo.py) and reorganizes that workflow into separate modules for preprocessing, feature inspection, training, and prediction.

## Project Goal

The goal of this repository is to show a simple end-to-end classification workflow using a decision tree model:

- load the Iris dataset
- split the data into training and testing sets
- inspect features and sample rows
- train a model
- make predictions
- evaluate model accuracy

## Main Entry Point

Run the project from [__main__.py](ML_Classifier/__main__.py).

```python
python -m __main__
```

This script coordinates the full demo by calling functions exported through [src/__init__.py](ML_Classifier/src/__init__.py).

## Module Overview

### [src/preprocess.py](ML_Classifier/src/preprocess.py)

Responsible for loading the Iris dataset and splitting it into:

- `x_train`
- `x_test`
- `y_train`
- `y_test`
- `flower_names`
- `feature_names`

Main function:

- `load_and_split_data()`

### [src/features.py](ML_Classifier/src/features.py)

Provides helper functions for inspecting the dataset in a readable way.

Main functions:

- `get_dataset_summary()`
- `get_sample_rows()`

### [src/train.py](ML_Classifier/src/train.py)

Handles model training and model testing using a decision tree classifier.

Main functions:

- `train_model()`
- `test_model()`

### [src/predict.py](ML_Classifier/src/predict.py)

Handles prediction output and evaluation formatting.

Main functions:

- `predict_model()`
- `evaluate_predictions()`
- `model_accuracy()`

## Current Workflow

The modular flow is:

1. `load_and_split_data()` loads the dataset and prepares train/test data.
2. `get_dataset_summary()` and `get_sample_rows()` organize readable dataset details.
3. `train_model()` trains a `DecisionTreeClassifier`.
4. `predict_model()` creates predictions on the test set.
5. `evaluate_predictions()` formats detailed prediction results.
6. `model_accuracy()` calculates the final accuracy score.

## Tests

The repository uses structured module-level sniff tests rather than a full assertion-heavy test suite.

Available test files:

- [tests/test_preprocess.py](ML_Classifier/tests/test_preprocess.py)
- [tests/test_features.py](ML_Classifier/tests/test_features.py)
- [tests/test_train.py](ML_Classifier/tests/test_train.py)
- [tests/test_predict.py](ML_Classifier/tests/test_predict.py)

Example test runs:

```python
python -m tests.test_preprocess
python -m tests.test_features
python -m tests.test_train
python -m tests.test_predict
```

Test output is captured by [utils/run_tests.py](ML_Classifier/utils/run_tests.py) and appended to:

- [tests/data/test_data.txt](ML_Classifier/tests/data/test_data.txt)

## Dependencies and Design Notes

This project uses the Iris dataset provided by `scikit-learn`.

Although the data is internally represented using NumPy arrays, NumPy is not directly used as the focus of the project. The code stays centered on the machine learning workflow rather than low-level array work.

Pandas is also not used in this version of the project because the Iris dataset is already clean and structured.

This design keeps the implementation focused on:

- data loading and splitting
- feature inspection and summarization
- model training
- prediction and evaluation

If the project is later expanded to use external CSV files or more complex preprocessing, pandas and more direct NumPy usage would make sense to introduce.

## Repository Notes

- [archive/main_demo.py](ML_Classifier/archive/main_demo.py) is preserved as the original classroom script.
- [CONTENTS.md](ML_Classifier/CONTENTS.md) documents the repository structure and execution flow.
- [ML_Classifier/tests/](ML_Classifier/tests) contains the unit tests for the project