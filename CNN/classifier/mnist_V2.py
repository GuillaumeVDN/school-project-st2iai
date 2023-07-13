# # the data, shuffled and split between train and test sets
# (X_train, Y_train), (X_test, Y_test) = mnist.load_data()

# print("X_train shape:", X_train.shape)
# print("Y_train shape:", Y_train.shape)
# print("X_test shape:", X_test.shape)
# print("Y_test shape:", Y_test.shape)

# # Console output:
# # X_train shape: (60000, 28, 28)
# # Y_train shape: (60000,)
# # X_test shape: (10000, 28, 28)
# # Y_test shape: (10000,)

# Importing libraries
from keras.models import Sequential
from keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    BatchNormalization,
    Dropout,
)
from keras.preprocessing.image import ImageDataGenerator
from keras.utils import to_categorical
from keras.datasets import mnist

# Load the MNIST dataset
(X_train, Y_train), (X_test, Y_test) = mnist.load_data()

num_classes = 10
Y_train = to_categorical(Y_train, num_classes)
Y_test = to_categorical(Y_test, num_classes)

# Reshape the input data to match the input shape of the first convolutional layer
X_train = X_train.reshape(X_train.shape[0], 28, 28, 1)
X_test = X_test.reshape(X_test.shape[0], 28, 28, 1)


classifier = Sequential()
classifier.add(Conv2D(32, kernel_size=3, activation="relu", input_shape=(28, 28, 1)))
classifier.add(BatchNormalization())
classifier.add(Conv2D(32, kernel_size=3, activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Conv2D(32, kernel_size=5, strides=2, padding="same", activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Dropout(0.4))

classifier.add(Conv2D(64, kernel_size=3, activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Conv2D(64, kernel_size=3, activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Conv2D(64, kernel_size=5, strides=2, padding="same", activation="relu"))
classifier.add(BatchNormalization())
classifier.add(Dropout(0.4))

classifier.add(Conv2D(128, kernel_size=4, activation="relu"))
classifier.add(BatchNormalization())

classifier.add(Flatten())

classifier.add(Dropout(0.4))

classifier.add(Dense(10, activation="softmax"))

classifier.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# Fitting the CNN to the images
print("Fitting the CNN to the images...")
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

training_set = train_datagen.flow(X_train, Y_train, batch_size=32)

test_set = test_datagen.flow(X_test, Y_test, batch_size=32)

classifier.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=25,
    validation_data=test_set,
    validation_steps=len(test_set),
)

# Saving the model
print("Saving the model...")
classifier.save("CNN/models/mnist_V2_model.h5")
print("Model saved successfully!")
