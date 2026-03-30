"""
This file imports features from the preprocess module and from the sklearn library.
The sklearn library contains many machine learning algorithms.
In this exercise we are only using the Iris dataset with its related features and labels.
"""
from __future__ import annotations


"""
The get_dataset_summary function returns a dictionary with the following keys:
- x.shape → tuple describing dimensions → (150, 4)
- x.shape[0] → first dimension → 150 (rows = samples)
- int(...) → forces it into a native Python int
- feature_names → array of strings → [
    'sepal length (cm)', 
    'sepal width (cm)', 
    'petal length (cm)', 
    'petal width (cm)'
    ]
- flower_names → array of strings → [
    'setosa',
    'versicolor', 
    'virginica'
    ]
"""
def get_dataset_summary(x, feature_names, flower_names):
    return {
        "num_samples": int(x.shape[0]),
        "num_features": int(x.shape[1]),
        "feature_names": [str(name) for name in feature_names],
        "flower_names": [str(name) for name in flower_names],
    }


"""
The get_sample_rows function returns a list of dictionaries with the following keys:
- index → index of the sample
- sepal_length → sepal length of the sample
- sepal_width → sepal width of the sample
- petal_length → petal length of the sample
- petal_width → petal width of the sample
- flower_type → flower type of the sample
- flower_name → flower name of the sample
"""
def get_sample_rows(x, y, flower_names, n: int = 5):
    sample_rows = []

    for i in range(min(n, len(x))):
        sample_rows.append(
            {
                "index": int(i + 1),
                "sepal_length": float(x[i, 0]),
                "sepal_width": float(x[i, 1]),
                "petal_length": float(x[i, 2]),
                "petal_width": float(x[i, 3]),
                "flower_type": int(y[i]),
                "flower_name": str(flower_names[y[i]]).capitalize(),
            }
        )

    return sample_rows

"""
To use this module use:
from src.features import get_dataset_summary, get_sample_rows
"""