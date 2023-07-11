from sklearn.svm import SVC
from keras.datasets import mnist
import joblib

(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_test = X_test.reshape((X_test.shape[0], -1))

print("Loading model from file...")
classifier_from_file = joblib.load('svm_model_rbf.pkl')
print("Loaded model from file!")

print("Making new predictions...")
y_pred = classifier_from_file.predict(X_test)

correct = 0
incorrect = 0

print("Calculating correct prediction rate...")
for i in range(len(y_pred) - 1):
    if y_pred[i] == y_test[i]:
        correct += 1
    else:
        incorrect += 1

validation = round((correct / (correct + incorrect)) * 100, 5)

print("Correct predictions : ", correct)
print("Incorrect predictions : ", incorrect)
print("Validation rate : ", validation, "%")