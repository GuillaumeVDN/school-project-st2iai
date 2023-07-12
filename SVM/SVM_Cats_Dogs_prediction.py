from keras.preprocessing.image import ImageDataGenerator
import joblib

test_path = "../archive/dataset/test_set"

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(28, 28),
    batch_size=10000,
    color_mode='grayscale',
    class_mode='sparse')

X_test, Y_test = next(test_generator)

X_test = X_test.reshape(len(X_test), -1)

print("Loading model from file...")
classifier_from_file = joblib.load('Models/svm_model_cats_poly_5.pkl')
print("Loaded model from file!")

print("Making new predictions...")
y_pred = classifier_from_file.predict(X_test)

correct = 0
incorrect = 0

print("Calculating correct prediction rate...")
for i in range(len(y_pred) - 1):
    if y_pred[i] == Y_test[i]:
        correct += 1
    else:
        incorrect += 1

validation = round((correct / (correct + incorrect)) * 100, 5)

print("Correct predictions : ", correct)
print("Incorrect predictions : ", incorrect)
print("Validation rate : ", validation, "%")
