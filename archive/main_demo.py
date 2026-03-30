"""
This is the main_demo.py done in class.
It uses the toy dataset 
to demonstrate a decision tree classifier.
"""
from __future__ import annotations

from sklearn import datasets # This imports the dataset from sklearn for us to be able to access the necessary information
from sklearn.model_selection import train_test_split # This function splits the dataset into a training set and a testing set
from sklearn.tree import DecisionTreeClassifier # The tree file contains the DecisionTreeClassifier class which we will be using
from sklearn.metrics import accuracy_score # The metrics file contains the functions necessary for calculating accuracy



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
iris = datasets.load_iris()
x = iris.data # raw data from the dataset for training.
y = iris.target # target data for calculating accurate results
flower_names = iris.target_names # declares the names of the flowers as imported from the iris dataset.


print("\n\n")
print("=" * 50)
print("IRIS DATASET - FLOWER CLASSIFICATION using Machine Learning")
print("=" * 50)
print("\n\n")


print(f"\tTotal number of flowers in the the dataset: {x.shape[0]}")
print(f"\tTotal number of features for each flower: {x.shape[1]}")

"""
We use for loop to print the measurments (features), types of flowers in the dataset (target classes),
and the first five rows of the dataset which corespond to the features used.
"""
print(f"\tThe 4 measurments (features) are:")
for each_feature in iris.feature_names: # for loop telling the user what each feature is.
    print(f"\t\t- {each_feature}")


print(f"\tThe 3 types of flowers (target classes) are:")
for each_flower in flower_names: # for loop telling the user the flower names used in the dataset.
    print(f"\t\t- {each_flower.capitalize()}")
print("\n\n")


print(f"\t*** here are the first 5 rows of of the data: ***")
print("=" * 50)


for i in range(5): # for loop defining i for printing the first 5 rows of the datase
    print(f"\tFlower #{i + 1}: ")
    print(f"\t\tSepal Length: {x[i, 0]}")
    print(f"\t\tSepal Width: {x[i, 1]}")
    print(f"\t\tPetal Length: {x[i, 2]}")
    print(f"\t\tPetal Width: {x[i, 3]}")
    print(f"\t\tFlower type: {y[i]}")
    print("\n\n")
    print(f"\t\t This flower is a: {flower_names[y[i]].capitalize()}") # this brings in the flower_names as a list and capitalizes them.
    print("\n\n")


"""
Once we define the training and testing sets, we can proceed to train the model.
"""
# This sets the training vs testing split and the randomness factor. 20% of the dataset is set aside for testing.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42) 
print("\n\n")
print("\t*** Splitting data into training and testing sets: ***")
print(f"\t\tNumber of flowers in the the training (study) set: {len(x_train)}")
print(f"\t\tNumber of flowers in the testing set (Quiz the model): {len(x_test)}")
print("\n\n")

"""
Using a decision tree classifier to train the model enables us to shape the data into various usable forms including:
- Graphs
- Decision tree visualizations
- Table of feature importance
- Lists of predictions
- Lists of probabilities
- Confusion matrices
"""
model = DecisionTreeClassifier(max_depth=3, random_state=42) # max_depth is the maximum depth of the tree. random_state is the random seed.
print("\t*** The model has been created: ***")
print(f"\t*** The model has the following parameters: ***")
print(f"\t\tmax_depth: {model.get_params()['max_depth']}")
print(f"\t\trandom_state: {model.get_params()['random_state']}")
print("\n\n")


print("\t*** Now we will train the model using the training data: ***")
model.fit(x_train, y_train)
print("\t*** The model has made its predictions on the testing data: ***")

print("\t*** Now we will evaluate the AI student model's performance using the testing data: ***")
predictions = model.predict(x_test) # stores the model’s predictions on the test set.
acc = accuracy_score(y_test, predictions) # stores the returned accuracy value.
print(f"\t*** The model's accuracy on the testing data is: {acc * 100:.2f}% ***") # Print the accuracy as a percentage with two decimal places.
num_correct =sum(predictions == y_test)
num_total = len(y_test)


"""
Now that the model has been trained and tested, we can now make predictions on new data.
We will use the model to predict the species of a flower based on:
- sepal length, 
- sepal width, 
- petal length, 
- petal width.

Expected outcome is:
    - Iris Setosa (if all measurements are small)
    - Iris Versicolor (if sepal length is greater than 5.5)
    - Iris Virginica (if petal length is greater than 5.5)
"""
print(f"\t*** Detailed Results by our AI student on the testing data: ***")
print("=" * 50)
for i, (predicted, actual) in enumerate(zip(predictions, y_test)):

    predicted_name = flower_names[predicted].capitalize()
    actual_name = flower_names[actual].capitalize()

    if predicted == actual:
        result = "Correct"
    else:
        result = "Incorrect"

    print(f"\t\tFlower {i+1}: Predicted '{predicted_name}' - Actual '{actual_name}' - Result: {result}")
print("\n\n")
print("=" * 50)
print()