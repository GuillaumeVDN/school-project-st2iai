from sklearn.svm import SVC
from keras.datasets import mnist
import joblib

print("Getting data...")
# the data, shuffled and split between train and test sets
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Reshape the data to two dimensions
#X_train = X_train.reshape((X_train.shape[0], -1))

print("Fitting model...")
classifier = SVC(kernel = 'poly', random_state = 0, degree = 5)
classifier.fit(X_train, y_train)

# Save the model to a file
joblib.dump(classifier, 'Models/svm_model_poly_5.pkl')
print("Model saved")


