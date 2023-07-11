from sklearn.svm import SVC
from keras.datasets import mnist
import joblib

# the data, shuffled and split between train and test sets
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Reshape the data to two dimensions
X_train = X_train.reshape((X_train.shape[0], -1))

#classifier = SVC(kernel = 'linear', random_state = 0)
classifier = SVC(kernel = 'rbf', random_state = 0)
classifier.fit(X_train, y_train)

# Save the model to a file
joblib.dump(classifier, 'svm_model_linear.pkl')
print("Model saved")


