"""
train.py is where the model is trained.
The module will be responsible for training the model using the training data.
"""
from __future__ import annotations


from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

"""
Using a decision tree classifier to train the model enables us to shape the data into various usable forms including:
- Graphs
- Decision tree visualizations
- Table of feature importance
- Lists of predictions
- Lists of probabilities
- Confusion matrices
"""


"""
train_model() is where the model is trained.
It uses X and Y as input and output variables commonly used in NumPy-based workflows.
X is the independent variable (features) and Y is the dependent variable (target).
model.fit() is the method used to train the model.
It takes two arguments: the training data and the training labels.
Therefore
    x_train and y_train are passed as arguments to the fit() method.
"""
def train_model(x_train, y_train):
    # max_depth is the maximum depth of the tree. random_state is the random seed.
    model = DecisionTreeClassifier(max_depth=3, random_state=42)     
    model.fit(x_train, y_train)

    return model


"""
test_model() is where the model is tested.
It uses the trained model to make predictions on the test data.
It then calculates the accuracy of the model by comparing the predictions to the actual values.
It returns the accuracy, number of correct predictions, and total number of predictions.
"""
def test_model(model: DecisionTreeClassifier, x_test, y_test):
    # Predictions are made by taking the trained model and applying the x_test data to the predict() method.
    # The accuracy is calculated by comparing the predictions to the actual values using the accuracy_score() function from sklearn.metrics.
    # The accuracy is then returned along with the number of correct predictions and the total number of predictions.
    # The accuracy is calculated by taking the sum of the predictions that are equal to the actual values and dividing it by the total number of predictions.
    # The accuracy is then returned as a float.
    predictions = model.predict(x_test)
    acc = accuracy_score(y_test, predictions)
    num_correct = sum(predictions == y_test)
    num_total = len(y_test)

    return predictions, acc, num_correct, num_total


"""
To use this module in another file, you would need to import it and call the functions.
Example:
    from train import train_model, test_model
    model = train_model(x_train, y_train)
    predictions, acc, num_correct, num_total = test_model(model, x_test, y_test)
"""