# Repository Contents

```text
project_root/
│
├── archive/
│   └── main_demo.py
│
├── data/
│   ├── processed/
│   └── raw/
│       └── raw.csv
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── features.py
│   ├── train.py
│   └── predict.py
│
├── tests/
│   ├── data/
│   │   └── test_data.txt
│   ├── __init__.py
│   ├── test_preprocess.py
│   ├── test_features.py
│   ├── test_train.py
│   └── test_predict.py
│
├── utils/
│   ├── __init__.py
│   └── run_tests.py
│
├── __main__.py
├── CONTENTS.md
└── README.md
```

## Execution Flow

```text
__main__.py
│
├── imports from src/__init__.py
│
├── src/preprocess.py
│   └── loads Iris data and splits train/test sets
│
├── src/features.py
│   └── builds dataset summary and sample-row views
│
├── src/train.py
│   └── trains and tests the decision tree model
│
├── src/predict.py
│   └── formats predictions and calculates accuracy
│
└── tests/*.py
    └── logs structured test output to tests/data/test_data.txt
```

---

## 1. archive/

**Purpose:** Preserves the original classroom demo script for reference.

- **main_demo.py** Original monolithic Iris classification demo used in class.

---

## 2. data/

**Purpose:** Stores project data folders.

- **processed/** Reserved space for processed datasets or generated outputs.
- **raw/** Stores raw input data files.
- **raw/raw.csv** Current raw CSV data file kept in the raw-data folder.

---

## 3. src/

**Purpose:** Contains the modular application code for the Iris machine learning workflow.

- **__init__.py** Re-exports the main package functions so they can be imported from `src`.
- **preprocess.py** Loads the Iris dataset and splits it into training and testing sets.
- **features.py** Builds dataset summaries and sample-row feature views.
- **train.py** Trains the decision tree model and tests model performance.
- **predict.py** Makes predictions, evaluates detailed results, and calculates accuracy.

---

## 4. tests/

**Purpose:** Contains structured sniff tests for each module in the workflow.

- **data/** Holds generated test output logs.
- **data/test_data.txt** Stores captured output from test runs.
- **__init__.py** Marks the directory as a Python package.
- **test_preprocess.py** Tests dataset loading and training/testing splits.
- **test_features.py** Tests dataset summary and sample-row feature helpers.
- **test_train.py** Tests model training, predictions, and accuracy reporting.
- **test_predict.py** Tests prediction formatting, evaluation results, and accuracy calculation.

---

## 5. utils/

**Purpose:** Contains helper utilities shared by the test modules.

- **__init__.py** Marks the directory as a Python package.
- **run_tests.py** Captures printed test output and appends it to the shared test log file.

---

## 6. __main__.py

**Purpose:** Main execution entry point for running the modular Iris classification demo.

---

## 7. CONTENTS.md

**Purpose:** Documents the current repository structure and execution flow.

---

## 8. README.md

**Purpose:** Provides the project overview, usage notes, and high-level explanation of the repository.