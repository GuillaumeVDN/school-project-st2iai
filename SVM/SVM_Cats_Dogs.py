from keras.preprocessing.image import ImageDataGenerator
from sklearn.svm import SVC
import joblib

print("Getting training data...")

train_path = "../archive/dataset/training_set"

train_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(28, 28),
    batch_size=60000,
    color_mode='grayscale',
    class_mode='sparse')

X_train, Y_train = next(train_generator)

X_train = X_train.reshape(len(X_train), -1)

print("Fitting model...")
classifier = SVC(kernel = 'poly', random_state = 0, degree = 5)
classifier.fit(X_train, Y_train)

# Save the model to a file
joblib.dump(classifier, 'Models/svm_model_cats_poly_5.pkl')
print("Model saved")

