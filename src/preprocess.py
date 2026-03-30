"""
Preprocessing module is responsible for cleaning and preparing the data.
The Iris dataset is already very clean so we will only be importing the data 
and splitting it into features and labels.
The module will also be responsible for splitting the data into training and testing sets.
"""
from __future__ import annotations

from sklearn import datasets
from sklearn.model_selection import train_test_split


"""
For this demo, we will use the iris dataset.
The iris database is a toy dataset used for learning and testing
decision tree classifiers.
The dataset contains 150 flowers, each with 4 features:
sepal length, sepal width, petal length, petal width.
The dataset also contains 150 labels, which are the species of the flowers.
The species are:
- Iris Setosa
- Iris Versicolour
- Iris Virginica
The dataset is available in the sklearn library.
"""


"""
The load_and_split_data function loads the iris dataset and splits it into
training and testing sets.

iris = datasets.load_iris() loads the iris dataset.
x = iris.data assigns the features to x.
y = iris.target assigns the labels to y.
flower_names = iris.target_names assigns the flower names to flower_names.

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
splits the data into training and testing sets.

test_size=0.2 means 20% of the data will be used for testing.

The function returns the training and testing sets for both features and labels,
as well as the flower names.
"""
def load_and_split_data(test_size: float = 0.2, random_state: int = 42):
    iris = datasets.load_iris()
    x = iris.data  # feature matrix (150 samples, 4 features)
    y = iris.target  # labels (0, 1, 2 for each flower type)
    flower_names = iris.target_names
    feature_names = iris.feature_names

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    return x_train, x_test, y_train, y_test, flower_names, feature_names