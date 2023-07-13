# Importing libraries
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.preprocessing.image import ImageDataGenerator
from keras.utils import to_categorical
from keras.datasets import mnist

# -------------Load the MNIST dataset----------- #
(X_train, Y_train), (X_test, Y_test) = mnist.load_data()

num_classes = 10
Y_train = to_categorical(Y_train, num_classes)
Y_test = to_categorical(Y_test, num_classes)

X_train = X_train.reshape(X_train.shape[0], 28, 28, 1)
X_test = X_test.reshape(X_test.shape[0], 28, 28, 1)


# -------------Define classifier----------- #
print("Initializing the CNN...")
classifier = Sequential()
print("First convolutional layer...")
classifier.add(Conv2D(32, (3, 3), input_shape=(28, 28, 1), activation="relu"))
classifier.add(MaxPooling2D(pool_size=(2, 2)))
print("Second convolutional layer...")
classifier.add(Conv2D(32, (3, 3), activation="relu"))
classifier.add(MaxPooling2D(pool_size=(2, 2)))
print("Flattening...")
classifier.add(Flatten())
print("Full connection...")
classifier.add(Dense(units=128, activation="relu"))
classifier.add(Dense(units=10, activation="sigmoid"))
print("Compiling the CNN...")
classifier.compile(
    optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
)

# -------------Fitting the CNN to the images----------- #
print("Fitting the CNN to the images...")
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)


# -------------Load the dataset----------- #
training_set = train_datagen.flow(X_train, Y_train, batch_size=32)

test_set = test_datagen.flow(X_test, Y_test, batch_size=32)

# -------------Start training----------- #
classifier.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=25,
    validation_data=test_set,
    validation_steps=len(test_set),
)

# -------------Save the model----------- #
print("Saving the model...")
classifier.save("CNN/models/mnist_model.h5")
print("Model saved successfully!")
