"""
predict.py is where the model is used to make predictions.
The module will be responsible for making predictions on new data using the trained model.


"""
from __future__ import annotations


"""
predict_model is a small function that does one thing.
It takes the trained model and the test data as inputs and returns the predictions.
The predictions are then used to evaluate the model.
"""
def predict_model(model, x_test):
    return model.predict(x_test)


"""
evaluate_predictions is used as a more detailed data return from the trained model.
It uses a loop to evaluate the predictions as compared to the actual data.

"""
def evaluate_predictions(predictions, y_test, flower_names):
    results = []

    for i, (predicted, actual) in enumerate(zip(predictions, y_test)):
        predicted_name = flower_names[predicted].capitalize()
        actual_name = flower_names[actual].capitalize()

        result = "Correct" if predicted == actual else "Incorrect"

        results.append({
            "index": i + 1,
            "predicted": predicted_name,
            "actual": actual_name,
            "result": result,
        })

    return results


"""
model_accuracy returns the accuracy score of the model by calculating the preditcions against the actual values.
The formula for calulating this is accuracy = (TP + TN) / (TP + TN + FP + FN)
Where:
TP = True Positives
TN = True Negatives
FP = False Positives
FN = False Negatives
"""
def model_accuracy(predictions, y_test):
    correct_predictions = int(sum(predictions == y_test))
    total_predictions = int(len(y_test))

    if total_predictions == 0:
        return 0.0

    return correct_predictions / total_predictions
